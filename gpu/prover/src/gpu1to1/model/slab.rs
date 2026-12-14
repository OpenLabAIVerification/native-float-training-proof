//! R-3, R-10, R-12 (g): the LIFO plan of the Secret slab, a host model.
//!
//! A plan is a list of mark, alloc and release steps built from public
//! parameters only. `high_water` replays it as `k2::slab` does (each alloc
//! rounded up to `ALIGN`) and refuses a plan that is not LIFO. `check`
//! refuses a plan whose high-water mark is past a cap; the prover calls it
//! before proving, then makes the slab at that size.
//!
//! Workspaces (R-3): each slab user states its allocations, in order, as a
//! pure function of its shape: `k5_commit_ws`, `a7_padcomb_ws`,
//! `a7_mask_ws`. `port_plan` is the 1:1 port's plan; `v1_plan` is the
//! layer plan of spec R-12 (g) for v1 twins (pads on the host or resident).

use zkml_reduction::hash_pcs::{hiding_pad_len, lc_split};

/// Sub-allocation alignment of the device slab (`k2::slab::ALIGN`).
pub const ALIGN: usize = 256;
/// Bytes of one base element (Goldilocks) and one extension element.
pub const B_BYTES: usize = 8;
pub const E_BYTES: usize = 8 * crate::goldilocks::EXT_DEGREE;

/// One plan step. `Release` pops the last open `Mark`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Mark,
    Alloc(usize),
    Release,
}

/// A LIFO plan; each step has a label for refusal messages.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    steps: Vec<(Step, &'static str)>,
}

/// Bytes the slab takes for an allocation of `bytes` (0 takes `ALIGN`).
pub fn rounded(bytes: usize) -> Option<usize> {
    bytes.max(1).checked_next_multiple_of(ALIGN)
}

impl Plan {
    pub fn new() -> Plan {
        Plan::default()
    }
    pub fn mark(&mut self, at: &'static str) -> &mut Plan {
        self.steps.push((Step::Mark, at));
        self
    }
    pub fn alloc(&mut self, at: &'static str, bytes: usize) -> &mut Plan {
        self.steps.push((Step::Alloc(bytes), at));
        self
    }
    pub fn release(&mut self, at: &'static str) -> &mut Plan {
        self.steps.push((Step::Release, at));
        self
    }
    /// One region: a mark, `allocs` in order, then its release.
    pub fn region(&mut self, at: &'static str, allocs: &[usize]) -> &mut Plan {
        self.mark(at);
        for &b in allocs {
            self.alloc(at, b);
        }
        self.release(at)
    }
    pub fn steps(&self) -> &[(Step, &'static str)] {
        &self.steps
    }

    /// The largest slab top over the plan. Errors: a release with no open
    /// mark, a mark left open at the end, or a size that overflows.
    pub fn high_water(&self) -> Result<usize, String> {
        let (mut top, mut hw) = (0usize, 0usize);
        let mut marks: Vec<usize> = Vec::new();
        for (i, &(st, at)) in self.steps.iter().enumerate() {
            match st {
                Step::Mark => marks.push(top),
                Step::Alloc(b) => {
                    let r = rounded(b).ok_or_else(|| format!("step {i} ({at}): size overflows"))?;
                    top = top.checked_add(r).ok_or_else(|| format!("step {i} ({at}): top overflows"))?;
                    hw = hw.max(top);
                }
                Step::Release => {
                    top = marks.pop().ok_or_else(|| format!("step {i} ({at}): release with no open mark"))?;
                }
            }
        }
        if !marks.is_empty() {
            return Err(format!("{} mark(s) left open at the end", marks.len()));
        }
        Ok(hw)
    }

    /// `high_water`, refused when it is past `cap` (R-10 check).
    pub fn check(&self, cap: usize) -> Result<usize, String> {
        let hw = self.high_water()?;
        if hw > cap {
            return Err(format!("slab plan high-water {hw} B is past the cap {cap} B"));
        }
        Ok(hw)
    }
}

/// Ligero shape of a commitment of `n_vars` (the pin's `lc_split`):
/// `(m_rows, m_cols, pad_cols)`; `pad_cols` is 0 when not hiding.
pub fn ligero_shape(n_vars: usize, queries: usize, hiding: bool) -> (usize, usize, usize) {
    let lc = lc_split(n_vars, queries);
    let pad = if hiding { hiding_pad_len(n_vars, queries) } else { 0 };
    (1usize << (n_vars - lc), 1usize << lc, pad)
}

/// K5 `commit_o` slab form: the pad, the encoding, then its transpose
/// (R-12 (g)); the transpose is as large as the encoding.
pub fn k5_commit_ws(m_rows: usize, m_cols: usize, pad_cols: usize) -> Vec<usize> {
    let mut v = Vec::with_capacity(3);
    if pad_cols > 0 {
        v.push(m_rows * pad_cols * B_BYTES);
    }
    let enc = m_rows * 2 * m_cols * B_BYTES;
    v.push(enc);
    v.push(enc);
    v
}

/// A7 H13 slab form: the stored pad (`m_rows x pad_cols` base elements).
pub fn a7_padcomb_ws(m_rows: usize, pad_cols: usize) -> Vec<usize> {
    vec![m_rows * pad_cols * B_BYTES]
}

/// A7 H14 slab form: message rows `EXT_DEGREE m`, pad rows `EXT_DEGREE
/// pad_cols` (if any), then the interleaved codeword (`n_enc` ext elements).
pub fn a7_mask_ws(m: usize, pad_cols: usize, n_enc: usize) -> Vec<usize> {
    let d = crate::goldilocks::EXT_DEGREE;
    let mut v = vec![d * m * B_BYTES];
    if pad_cols > 0 {
        v.push(d * pad_cols * B_BYTES);
    }
    v.push(n_enc * E_BYTES);
    v
}

/// Public shape of a proof, as the prover binary knows it before proving.
#[derive(Clone, Copy, Debug)]
pub struct ProofShape {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_ff_vars: usize,
    pub n_dim_vars: usize,
    pub n_q_heads: usize,
    pub n_vocab_vars: usize,
    pub queries: usize,
    /// Any hiding bit set: commitments carry pads, openings masks.
    pub hiding: bool,
}

fn log2_ceil(n: usize) -> usize {
    n.max(1).next_power_of_two().trailing_zeros() as usize
}

/// Bound on the `n_vars` of a port commitment [I]: the widths of
/// `shipped_shapes_clear_100_bits_in_both_modes` (embedding and
/// unembedding, MLP triple, fused heads, x0) plus the `s x d_ff` family.
pub fn port_max_commit_vars(p: &ProofShape) -> usize {
    let heads = log2_ceil(p.n_q_heads) + p.n_model_vars + p.n_dim_vars;
    [
        p.n_model_vars + p.n_vocab_vars,
        p.n_model_vars + p.n_ff_vars,
        heads,
        p.n_s_vars + p.n_model_vars,
        p.n_s_vars + p.n_ff_vars,
    ]
    .into_iter()
    .max()
    .unwrap_or(0)
}

/// The 1:1 port's plan: every slab region is local to one twin call, so the
/// plan is one region per (user, `n_vars`) up to the bound; its high-water
/// mark is the largest single region.
pub fn port_plan(p: &ProofShape) -> Plan {
    let mut plan = Plan::new();
    for nv in 1..=port_max_commit_vars(p) {
        let (m_rows, m_cols, pad) = ligero_shape(nv, p.queries, p.hiding);
        plan.region("k5.commit", &k5_commit_ws(m_rows, m_cols, pad));
        if p.hiding && pad > 0 {
            plan.region("a7.padcomb", &a7_padcomb_ws(m_rows, pad));
            plan.region("a7.mask", &a7_mask_ws(m_cols, pad, 2 * m_cols));
        }
    }
    plan
}

/// One v1 commitment, bytes on the device during its rows; `col` is the
/// transpose of the encoding, live with it until the root absorb.
#[derive(Clone, Copy, Debug)]
pub struct V1Commit {
    pub pad: usize,
    pub msg: usize,
    pub enc: usize,
    pub col: usize,
}

/// One v1 opening, bytes on the device during it (the pad only under
/// `PadHome::Host`; resident pads are in the layer region).
#[derive(Clone, Copy, Debug)]
pub struct V1Opening {
    pub commit: usize,
    pub enc: usize,
    pub msg: usize,
    pub mask: usize,
}

#[derive(Clone, Debug)]
pub struct V1Layer {
    pub commits: Vec<V1Commit>,
    /// P4 hiding commitments (X1, X3): pad and mask stack stay from X1 to
    /// the last X7 opening; encoding and transpose go at the root absorb.
    pub p4_hiding: Vec<V1Commit>,
    /// P4 openings of the layer body, then the epilogue openings.
    pub openings: Vec<V1Opening>,
}

/// R-12 (b): where pads live between commit and last opening.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadHome {
    /// Host Secret store, uploaded per opening (option H).
    Host,
    /// One slab region per layer, below every later region (option S).
    Slab,
}

/// Spec R-12 (g): P2 runs `l = 0 .. L-1`, one mark per layer; per commit
/// the pad first, then the encoding and transpose transient, released at
/// the root absorb (b0). P3 head transients are released before P4. P4 runs
/// `l = L-1 .. 0`: a mark at X1 holds the layer's hiding commitments; each
/// opening takes its own region; the X1 mark goes after the last opening,
/// then the layer's resident pads.
pub fn v1_plan(layers: &[V1Layer], head: &[usize], home: PadHome) -> Plan {
    let mut plan = Plan::new();
    for l in layers {
        plan.mark("p2.layer");
        for c in &l.commits {
            match home {
                PadHome::Slab => {
                    plan.alloc("p2.pad", c.pad);
                    plan.region("p2.commit", &[c.msg, c.enc, c.col]);
                }
                PadHome::Host => {
                    plan.region("p2.commit", &[c.pad, c.msg, c.enc, c.col]);
                }
            }
        }
        if home == PadHome::Host {
            plan.release("p2.layer");
        }
    }
    plan.region("p3.head", head);
    for l in layers.iter().rev() {
        plan.mark("p4.x1");
        for h in &l.p4_hiding {
            plan.alloc("p4.x1.pad", h.pad).alloc("p4.x1.mask", h.msg);
            plan.region("p4.x1.commit", &[h.enc, h.col]);
        }
        for o in &l.openings {
            match home {
                PadHome::Slab => plan.region("p4.open", &[o.enc, o.msg, o.mask]),
                PadHome::Host => {
                    let pad = l.commits.get(o.commit).map_or(0, |c| c.pad);
                    plan.region("p4.open", &[o.enc, o.msg, pad, o.mask])
                }
            };
        }
        plan.release("p4.x1");
        if home == PadHome::Slab {
            plan.release("p4.layer_pads");
        }
    }
    plan
}

/// R-10: bytes the host Secret store holds for `layers` before C4
/// (messages, codewords, and the pads under `PadHome::Host`).
pub fn v1_host_store_bytes(layers: &[V1Layer], home: PadHome) -> usize {
    let pad = |c: &V1Commit| if home == PadHome::Host { c.pad } else { 0 };
    layers.iter().flat_map(|l| l.commits.iter()).map(|c| c.msg + c.enc + pad(c)).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: f64 = 1e9;

    #[test]
    fn plan_replays_lifo_and_refuses_bad_plans() {
        let mut p = Plan::new();
        p.mark("a").alloc("a", 1).alloc("a", 300).mark("b").alloc("b", 256).release("b").release("a");
        assert_eq!(p.high_water(), Ok(256 + 512 + 256));
        assert!(p.check(1024).is_ok());
        let e = p.check(1023).unwrap_err();
        assert!(e.contains("past the cap"), "{e}");
        let mut q = Plan::new();
        q.alloc("x", 8).release("x");
        assert!(q.high_water().unwrap_err().contains("no open mark"));
        let mut r = Plan::new();
        r.mark("y").alloc("y", 8);
        assert!(r.high_water().unwrap_err().contains("left open"));
        let mut z = Plan::new();
        z.mark("z").alloc("z", usize::MAX).release("z");
        assert!(z.high_water().is_err(), "an overflowing size must refuse");
    }

    #[test]
    fn workspaces_follow_the_code_order() {
        assert_eq!(k5_commit_ws(4, 8, 0), vec![4 * 16 * 8, 4 * 16 * 8]);
        assert_eq!(k5_commit_ws(4, 8, 2), vec![4 * 2 * 8, 4 * 16 * 8, 4 * 16 * 8]);
        assert_eq!(a7_padcomb_ws(16, 64), vec![16 * 64 * 8]);
        let d = crate::goldilocks::EXT_DEGREE;
        assert_eq!(a7_mask_ws(64, 32, 128), vec![d * 64 * 8, d * 32 * 8, 128 * 8 * d]);
        assert_eq!(a7_mask_ws(64, 0, 128), vec![d * 64 * 8, 128 * 8 * d]);
    }

    fn shape(n_s: usize, hiding: bool) -> ProofShape {
        ProofShape {
            n_s_vars: n_s,
            n_model_vars: 11,
            n_ff_vars: 13,
            n_dim_vars: 6,
            n_q_heads: 32,
            n_vocab_vars: 17,
            queries: zkml_verifier::sound_inference::MIN_PCS_QUERIES,
            hiding,
        }
    }

    #[test]
    fn port_plan_bound_and_high_water() {
        // Llama-3.2-1B widths: d_model + vocab = 28 is the largest family.
        assert_eq!(port_max_commit_vars(&shape(7, false)), 28);
        assert_eq!(port_max_commit_vars(&shape(12, true)), 28);
        // Hiding off: the 2^28 encoding (2^29 x 8 B) and its transpose.
        assert_eq!(port_plan(&shape(7, false)).high_water(), Ok(1 << 33));
        let on = port_plan(&shape(7, true)).high_water().unwrap();
        let (m_rows, _, pad) = ligero_shape(28, shape(7, true).queries, true);
        assert_eq!(on, (1usize << 33) + rounded(m_rows * pad * 8).unwrap());
    }

    /// R-12 (a): the prover sets the slab up before it proves and
    /// exits on a slab fault before it writes the proof file.
    #[test]
    fn the_prover_binary_sets_up_first_and_fails_on_a_fault() {
        let src = include_str!("../../bin/zkml_prove_to_file.rs");
        let at = |pat: &str| src.find(pat).unwrap_or_else(|| panic!("`{pat}` not in the prover binary"));
        let setup = at("residency::setup_for_proof(&slab_shape)");
        let prove = at("prove_model_sound_batch_sv(");
        let verdict = at("residency::verdict()");
        let write = at("proof_wire::write_proof_file_spilled(");
        assert!(setup < prove, "the slab setup must come before the prove");
        assert!(prove < verdict && verdict < write, "the verdict must sit between prove and write");
        let tail = &src[verdict..write];
        // `seed_exit::exit_wiped` wipes the attempt seed, then exits (rule L6 after the draw).
        let exits = tail.contains("std::process::exit(1)") || tail.contains("seed_exit::exit_wiped(1)");
        assert!(exits, "a fault must exit before the write");
    }

    /// The R-10 example of the largest commitment at 1x4096, arm B.
    fn v1_layers(l: usize) -> Vec<V1Layer> {
        let gb = |x: f64| (x * GB) as usize;
        let big = V1Commit { pad: gb(0.731), msg: gb(1.074), enc: gb(2.147), col: gb(2.147) };
        let open = V1Opening { commit: 0, enc: gb(2.147), msg: gb(1.074), mask: gb(0.001) };
        (0..l).map(|_| V1Layer { commits: vec![big], p4_hiding: vec![], openings: vec![open, open] }).collect()
    }

    #[test]
    fn v1_plan_matches_the_design_note() {
        let h1 = v1_plan(&v1_layers(1), &[1 << 20], PadHome::Host).high_water().unwrap() as f64 / GB;
        let h16 = v1_plan(&v1_layers(16), &[1 << 20], PadHome::Host).high_water().unwrap() as f64 / GB;
        let s16 = v1_plan(&v1_layers(16), &[1 << 20], PadHome::Slab).high_water().unwrap() as f64 / GB;
        // H: 0.731 + 1.074 + 2 x 2.147 = 6.10 GB at every L; S: 16 x 0.731
        // + 1.074 + 2 x 2.147 = 17.06 GB.
        assert!((h1 - 6.099).abs() < 0.01 && (h16 - h1).abs() < 1e-6, "H {h1} {h16}");
        assert!((s16 - 17.064).abs() < 0.01, "S {s16}");
        assert!(v1_plan(&v1_layers(16), &[], PadHome::Slab).check(80 << 30).is_ok());
        assert!(v1_plan(&v1_layers(16), &[], PadHome::Slab).check(12 << 30).is_err());
        let hs = v1_host_store_bytes(&v1_layers(1), PadHome::Host) as f64 / GB;
        assert!((hs - 3.952).abs() < 0.01, "host store {hs}");
    }

    #[test]
    fn v1_plan_counts_the_p4_hiding_commitments() {
        const MB: usize = 1 << 20;
        let c = V1Commit { pad: MB, msg: 2 * MB, enc: 4 * MB, col: 4 * MB };
        let h = V1Commit { pad: MB, msg: MB, enc: 2 * MB, col: 2 * MB };
        let o = V1Opening { commit: 0, enc: 4 * MB, msg: 2 * MB, mask: MB };
        let layer = |p4: Vec<V1Commit>| vec![V1Layer { commits: vec![c], p4_hiding: p4, openings: vec![o, o] }];
        for home in [PadHome::Host, PadHome::Slab] {
            // No hiding: the P2 commit (1 + 2 + 4 + 4 MB) is the peak.
            assert_eq!(v1_plan(&layer(vec![]), &[MB], home).high_water(), Ok(11 * MB), "{home:?}");
            // 4 stacks hold 4 x 2 MB from X1; an opening (8 MB with its pad,
            // or 7 MB over the 1 MB resident pad) sits on top: 16 MB.
            assert_eq!(v1_plan(&layer(vec![h; 4]), &[MB], home).high_water(), Ok(16 * MB), "{home:?}");
        }
        let two = [layer(vec![h; 4]), layer(vec![h; 4])].concat();
        assert_eq!(v1_plan(&two, &[MB], PadHome::Slab).high_water(), Ok(17 * MB));
    }

    /// R-12 (c): the K2 forms without a stream argument (stream 0).
    const STREAM_LESS: [&str; 13] = [
        "::zeroed(",
        "::upload(",
        ".download()",
        ".download_into(",
        "h2d_bytes(",
        "d2h_bytes(",
        "h2d_bytes_by(",
        "d2h_bytes_by(",
        "upload_packed(",
        "download_bytes(",
        "::upload_fresh(",
        "SecretBuf::adopt(",
        ".as_dev()",
    ];

    /// The port files that use them, with the count each may not pass.
    const PORT_FORMS: &[(&str, usize)] = &[
        ("src/gpu1to1/a1a.rs", 9),
        ("src/gpu1to1/a1b.rs", 12),
        ("src/gpu1to1/a1b_deltas.rs", 5),
        ("src/gpu1to1/a1c.rs", 1),
        ("src/gpu1to1/a2a.rs", 9),
        ("src/gpu1to1/a2a/castblk.rs", 7),
        ("src/gpu1to1/a2b/exc.rs", 1),
        ("src/gpu1to1/a2b/witness.rs", 6),
        ("src/gpu1to1/a2b/zc.rs", 1),
        ("src/gpu1to1/a2c.rs", 13),
        ("src/gpu1to1/a4.rs", 3),
        ("src/gpu1to1/a5.rs", 2),
        ("src/gpu1to1/a5_ffi.rs", 5),
        ("src/gpu1to1/a6.rs", 6),
        ("src/gpu1to1/a7.rs", 20),
        ("src/gpu1to1/a8.rs", 23),
        ("src/gpu1to1/k1.rs", 5),
        ("src/gpu1to1/k2.rs", 13),
        ("src/gpu1to1/k2/secret.rs", 4),
        ("src/gpu1to1/k3.rs", 14),
        ("src/gpu1to1/k4.rs", 4),
        ("src/gpu1to1/k5.rs", 6),
        ("src/gpu1to1/mirror.rs", 3),
        ("src/gpu1to1/tests/a1b.rs", 2),
        ("src/gpu1to1/tests/a1b_deltas.rs", 2),
        ("src/gpu1to1/tests/a1c.rs", 8),
        ("src/gpu1to1/tests/a2a.rs", 7),
        ("src/gpu1to1/tests/a2b.rs", 7),
        ("src/gpu1to1/tests/a2c.rs", 9),
        ("src/gpu1to1/tests/a4.rs", 9),
        ("src/gpu1to1/tests/a6.rs", 2),
        ("src/gpu1to1/tests/a7.rs", 3),
        ("src/gpu1to1/tests/a8.rs", 3),
        ("src/gpu1to1/tests/k1.rs", 4),
        ("src/gpu1to1/tests/k2.rs", 95),
        ("src/gpu1to1/tests/k3.rs", 49),
        ("src/gpu1to1/tests/k4.rs", 3),
        ("src/gpu1to1/tests/k5.rs", 18),
        ("src/gpu1to1/tests/k6.rs", 5),
        ("src/gpu_ntt.rs", 1),
    ];

    fn code_of(line: &str) -> &str {
        if line.trim_start().starts_with("//") {
            return "";
        }
        line.find("//").map_or(line, |i| &line[..i])
    }

    fn forms_in(src: &str) -> usize {
        src.lines().map(|l| STREAM_LESS.iter().map(|p| code_of(l).matches(p).count()).sum::<usize>()).sum()
    }

    fn rs_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for e in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())).flatten() {
            let p = e.path();
            if p.is_dir() {
                rs_files(&p, out);
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push(p);
            }
        }
    }

    /// R-12 (c): a stream-less K2 form appears only in a port file, never
    /// more often than at the freeze, so new (v1) code passes a stream.
    #[test]
    fn r12_c_stream_less_k2_forms_stay_in_the_port_files() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut files = Vec::new();
        rs_files(&root.join("src"), &mut files);
        let mut bad = Vec::new();
        let mut total = 0;
        for f in &files {
            let rel = f.strip_prefix(root).unwrap_or(f).to_string_lossy().replace('\\', "/");
            if rel == "src/gpu1to1/model/slab.rs" {
                continue;
            }
            let n = forms_in(&std::fs::read_to_string(f).unwrap_or_default());
            total += n;
            let cap = PORT_FORMS.iter().find(|(p, _)| *p == rel).map_or(0, |&(_, c)| c);
            if n > cap {
                bad.push(format!("{rel}: {n} stream-less K2 calls (at most {cap})"));
            }
        }
        assert!(files.len() > 100 && total > 0, "the scan read {} files, {total} hits", files.len());
        assert!(bad.is_empty(), "stream-less K2 forms outside the port (R-12 (c)):\n{}", bad.join("\n"));
    }

    /// R-12 (c): the K5 slab commit and the residency files call no
    /// stream-less form and no implicit stream-0 helper.
    #[test]
    fn r12_c_slab_commit_and_residency_files_take_a_stream() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu1to1");
        let k5 = std::fs::read_to_string(root.join("k5.rs")).unwrap_or_default();
        let a = k5.find("\nfn commit_slab(").unwrap_or_else(|| panic!("no commit_slab in k5.rs"));
        let body = &k5[a..a + k5[a..].find("\n}\n").unwrap_or_else(|| panic!("commit_slab has no end"))];
        assert_eq!(forms_in(body), 0, "a stream-less K2 form in commit_slab");
        for bad in ["stream()", "sync(\"", "d2h_raw(", "twiddles_dev("] {
            assert!(!body.lines().any(|l| code_of(l).contains(bad)), "commit_slab calls {bad}");
        }
        assert_eq!(body.matches("Stream::main()").count(), 1, "commit_slab: only its wait on stream 0");
        for f in ["k2/slab.rs", "k2/host_store.rs", "k2/xfer.rs"] {
            let src = std::fs::read_to_string(root.join(f)).unwrap_or_default();
            assert!(!src.is_empty(), "{f} is empty");
            assert_eq!(forms_in(&src), 0, "a stream-less K2 form in {f}");
        }
    }
}
