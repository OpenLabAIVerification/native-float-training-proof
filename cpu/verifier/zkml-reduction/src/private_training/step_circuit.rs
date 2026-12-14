//! Bounded one-block CPU training relation, with every forward/backward edge
//! sharing private wires. Initial S4,D4,F2,V4; the legacy profile has eight
//! original trainable matrix tensors (104 scalars). An explicit optional profile
//! adds all three trainable normalization gains (11 tensors, 116 scalars). Native
//! GPU semantics are not inferred. Numeric profiles are fixed public metadata.
use super::arithmetic::{Circuit, Linear, Wire};
use super::{
    attention_circuit as attention, head_probability_circuit as probability, loss_circuit as loss,
    mlp_circuit as mlp, norm_circuit as norm,
};
use crate::dyadic::Dyadic;
use crate::goldilocks::Goldilocks as B;
use ark_ff::{One, Zero};
use std::collections::HashMap;
pub const WEIGHT_NAMES: [&str; 8] = ["embedding", "wq", "wo", "wk", "wv", "wgate", "wup", "wdown"];
pub const WEIGHT_LENGTHS: [usize; 8] = [16, 16, 16, 16, 16, 8, 8, 8];
pub const PARAMETER_COUNT: usize = 104;
pub const NORM_GAIN_NAMES: [&str; 3] = ["norm-attention-gain", "norm-mlp-gain", "norm-head-gain"];
/// Canonical parameter order for a validated profile. Legacy matrix roles remain
/// first; the explicit trainable-gain extension appends its three roles.
pub fn weight_names(p: &Profile) -> Vec<String> {
    let mut names = WEIGHT_NAMES
        .iter()
        .map(|name| (*name).to_owned())
        .collect::<Vec<_>>();
    if p.norms.iter().all(|n| n.trainable_gains) {
        names.extend(NORM_GAIN_NAMES.iter().map(|name| (*name).to_owned()));
    }
    names
}
/// Physical lengths in the same order as `weight_names`.
pub fn weight_lengths(p: &Profile) -> Vec<usize> {
    let mut lengths = WEIGHT_LENGTHS.to_vec();
    if p.norms.iter().all(|n| n.trainable_gains) {
        lengths.extend([4; 3]);
    }
    lengths
}
pub const ATTN_NAMES: [&str; 13] = [
    "x0", "n1", "x2", "g-x2", "g-n1", "wq", "wk", "wv", "wo", "g-wq", "g-wk", "g-wv", "g-wo",
];
pub const MLP_NAMES: [&str; 28] = [
    "x2",
    "xc",
    "n2",
    "wgate",
    "wup",
    "wdown",
    "gate",
    "up",
    "silu",
    "h",
    "h-operand",
    "mlp-out",
    "mlp-out-cast",
    "mlp-residual",
    "x3",
    "g-x3",
    "g-h",
    "g-silu",
    "g-up",
    "silu-prime",
    "g-gate",
    "g-n2-gate",
    "g-n2",
    "g-xc",
    "g-x2",
    "g-wgate",
    "g-wup",
    "g-wdown",
];
#[derive(Clone, Debug)]
pub struct Profile {
    pub attention: attention::Profile,
    pub mlp: mlp::Profile,
    pub norms: [norm::Profile; 3],
    pub probability: probability::Profile,
    pub loss: loss::Profile,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Profile,
    Length,
    Boundary,
    Attention,
    Mlp,
    Norm,
    Probability,
    Loss,
}
impl Profile {
    pub fn validate(&self) -> Result<(), Error> {
        self.attention.validate().map_err(|_| Error::Profile)?;
        self.mlp.validate().map_err(|_| Error::Profile)?;
        self.probability.validate().map_err(|_| Error::Profile)?;
        self.loss.validate().map_err(|_| Error::Profile)?;
        if self.mlp.sequence != 4
            || self.mlp.width != 4
            || self.mlp.ff != 2
            || self.probability.sequence != 4
            || self.probability.logical_vocab != 4
            || self.probability.storage_vocab != 4
            || self.loss.sequence != 4
            || self.loss.vocab != 4
        {
            return Err(Error::Profile);
        }
        let trainable_gains = self.norms[0].trainable_gains;
        for n in &self.norms {
            n.validate().map_err(|_| Error::Profile)?;
            // The extension is explicit and complete: either none of the three
            // gains are trainable, or all three are included in the statement.
            if n.rows != 4 || n.params.n_col != 2 || n.trainable_gains != trainable_gains {
                return Err(Error::Profile);
            }
        }
        Ok(())
    }
}
/// Values are the prover's private witness; no serialization/export of this
/// struct forms part of the public proof. Repeated boundaries must agree and
/// are IDENTIFIED into the very same wire by the compiler.
pub struct Trace {
    pub tokens: Vec<B>,
    pub weights: Vec<Vec<B>>,
    pub gradients: Vec<Vec<B>>,
    pub attention: Vec<Vec<B>>,
    pub mlp: Vec<Vec<B>>,
    pub norms: [Vec<Vec<B>>; 3],
    pub logits: Vec<B>,
    pub probabilities: Vec<B>,
    pub logit_gradient: Vec<B>,
    pub grad_normalized: Vec<B>,
    pub head_gradient: Vec<B>,
    pub scatter: Vec<B>,
    pub scalar_loss: B,
}
impl Trace {
    pub fn dummy(p: &Profile) -> Result<Self, Error> {
        p.validate()?;
        let lengths = weight_lengths(p);
        Ok(Self {
            tokens: vec![B::zero(); 4],
            weights: lengths.iter().map(|&n| vec![B::zero(); n]).collect(),
            gradients: lengths.iter().map(|&n| vec![B::zero(); n]).collect(),
            attention: vec![vec![B::zero(); 16]; 13],
            mlp: p
                .mlp
                .lengths()
                .map_err(|_| Error::Profile)?
                .iter()
                .map(|&n| vec![B::zero(); n])
                .collect(),
            norms: std::array::from_fn(|i| {
                p.norms[i]
                    .lengths()
                    .unwrap()
                    .iter()
                    .map(|&n| vec![B::zero(); n])
                    .collect()
            }),
            logits: vec![B::zero(); 16],
            probabilities: vec![B::zero(); 16],
            logit_gradient: vec![B::zero(); 16],
            grad_normalized: vec![B::zero(); 16],
            head_gradient: vec![B::zero(); 16],
            scatter: vec![B::zero(); 16],
            scalar_loss: B::zero(),
        })
    }
}
pub struct Compiled {
    pub circuit: Circuit,
    pub groups: Vec<(String, Vec<Wire>)>,
    pub nodes: HashMap<String, Vec<Wire>>,
    /// Named views of existing constrained wires for the separately versioned
    /// authenticated-forward-leaf statement. This metadata changes no gates.
    pub forward_anchors: HashMap<String, Vec<Wire>>,
}
struct Builder {
    c: Circuit,
    nodes: HashMap<String, Vec<Wire>>,
}
impl Builder {
    fn new() -> Self {
        Self {
            c: Circuit::new(),
            nodes: HashMap::new(),
        }
    }
    fn alloc(&mut self, v: B) -> Wire {
        self.c.alloc(v)
    }
    fn tensor(&mut self, name: &str, values: &[B]) -> Result<Vec<Wire>, Error> {
        if let Some(w) = self.nodes.get(name) {
            if w.len() != values.len()
                || w.iter().zip(values).any(|(&i, v)| self.c.witness[i] != *v)
            {
                return Err(Error::Boundary);
            }
            return Ok(w.clone());
        }
        let w = values.iter().map(|&x| self.alloc(x)).collect::<Vec<_>>();
        self.nodes.insert(name.into(), w.clone());
        Ok(w)
    }
    fn zero(&mut self, l: Linear) {
        self.c.assert_zero(l)
    }
    fn mul(&mut self, a: Wire, b: Wire) -> Wire {
        let w = self.alloc(self.c.witness[a] * self.c.witness[b]);
        self.c.assert_product(
            vec![(a, B::one())],
            vec![(b, B::one())],
            vec![(w, B::one())],
        );
        w
    }
    fn merge(
        &mut self,
        c: Circuit,
        groups: Vec<(String, Vec<Wire>)>,
        names: &[&str],
    ) -> Result<Vec<Wire>, Error> {
        if groups.len() != names.len() || c.witness.first() != Some(&B::one()) {
            return Err(Error::Boundary);
        }
        let mut map = vec![usize::MAX; c.witness.len()];
        map[0] = 0;
        map[1] = 1;
        for ((_, w), name) in groups.iter().zip(names) {
            let vals = w.iter().map(|&i| c.witness[i]).collect::<Vec<_>>();
            let dest = self.tensor(name, &vals)?;
            for (&old, new) in w.iter().zip(dest) {
                if map[old] != usize::MAX && map[old] != new {
                    return Err(Error::Boundary);
                }
                map[old] = new;
            }
        }
        for (i, &v) in c.witness.iter().enumerate().skip(1) {
            if map[i] == usize::MAX {
                map[i] = self.alloc(v)
            }
        }
        self.c.append_mapped(&c, &map);
        Ok(map)
    }
    fn matmul(
        &mut self,
        a: &[Wire],
        bt: bool,
        b: &[Wire],
        ct: bool,
        c: &[Wire],
        m: usize,
        k: usize,
        n: usize,
    ) {
        for i in 0..m {
            for j in 0..n {
                let mut l = vec![(c[i * n + j], -B::one())];
                for d in 0..k {
                    let x = if bt { a[d * m + i] } else { a[i * k + d] };
                    let y = if ct { b[j * k + d] } else { b[d * n + j] };
                    let w = self.mul(x, y);
                    l.push((w, B::one()))
                }
                self.zero(l)
            }
        }
    }
}
pub fn compile(p: &Profile, t: &Trace) -> Result<Compiled, Error> {
    p.validate()?;
    let weight_names = weight_names(p);
    let weight_lengths = weight_lengths(p);
    if t.tokens.len() != 4
        || t.weights.len() != weight_names.len()
        || t.gradients.len() != weight_names.len()
        || t.weights
            .iter()
            .zip(&weight_lengths)
            .any(|(v, &n)| v.len() != n)
        || t.gradients
            .iter()
            .zip(&weight_lengths)
            .any(|(v, &n)| v.len() != n)
        || t.logits.len() != 16
        || t.probabilities.len() != 16
        || t.logit_gradient.len() != 16
        || t.grad_normalized.len() != 16
        || t.head_gradient.len() != 16
        || t.scatter.len() != 16
    {
        return Err(Error::Length);
    }
    let mut b = Builder::new();
    let ids = b.tensor("tokens", &t.tokens)?;
    for (i, name) in weight_names.iter().enumerate() {
        b.tensor(name, &t.weights[i])?;
        b.tensor(&format!("g-{name}"), &t.gradients[i])?;
    }
    let a = attention::compile(
        &p.attention,
        &t.attention.iter().map(Vec::as_slice).collect::<Vec<_>>(),
    )
    .map_err(|_| Error::Attention)?;
    let attention_anchors = a.forward_anchors;
    let attention_map = b.merge(a.circuit, a.groups, &ATTN_NAMES)?;
    let mut forward_anchors = HashMap::new();
    for (name, wires) in attention_anchors {
        let mapped = wires
            .into_iter()
            .map(|wire| {
                attention_map
                    .get(wire)
                    .copied()
                    .filter(|&w| w != usize::MAX)
                    .ok_or(Error::Boundary)
            })
            .collect::<Result<Vec<_>, _>>()?;
        forward_anchors.insert(name, mapped);
    }
    let m = mlp::compile(&p.mlp, &t.mlp.iter().map(Vec::as_slice).collect::<Vec<_>>())
        .map_err(|_| Error::Mlp)?;
    b.merge(m.circuit, m.groups, &MLP_NAMES)?;
    let norm_names: [&[&str]; 3] = [
        &["x0", "r-attention", "n1", "g-n1", "g-attention-input"],
        &["xc", "r-mlp", "n2", "g-n2", "g-xc"],
        &["x3", "r-head", "nf", "g-nf", "g-x3"],
    ];
    for i in 0..3 {
        let n = norm::compile(
            &p.norms[i],
            &t.norms[i].iter().map(Vec::as_slice).collect::<Vec<_>>(),
        )
        .map_err(|_| Error::Norm)?;
        if p.norms[i].trainable_gains {
            let gradient_name = format!("g-{}", NORM_GAIN_NAMES[i]);
            let mut names = norm_names[i].to_vec();
            names.push(NORM_GAIN_NAMES[i]);
            names.push(gradient_name.as_str());
            // These two norm endpoints reuse the external parameter/gradient
            // wires already allocated above. Gains have no FP8 membership rule.
            b.merge(n.circuit, n.groups, &names)?;
        } else {
            // Keep the original five-group merge and its allocation exactly.
            b.merge(n.circuit, n.groups, norm_names[i])?;
        }
    }
    let prob = probability::compile(&p.probability, &t.logits, &t.probabilities)
        .map_err(|_| Error::Probability)?;
    b.merge(prob.circuit, prob.groups, &["logits", "probabilities"])?;
    let l = loss::compile(
        &p.loss,
        &[
            &t.probabilities,
            &t.tokens,
            &[t.scalar_loss],
            &t.logit_gradient,
        ],
    )
    .map_err(|_| Error::Loss)?;
    b.merge(
        l.circuit,
        l.groups,
        &["probabilities", "tokens", "loss", "g-logits"],
    )?;
    b.tensor("g-nf", &t.grad_normalized)?;
    b.tensor("g-head-embedding", &t.head_gradient)?;
    b.tensor("g-scatter", &t.scatter)?;
    let alphabet = (0..256)
        .map(|code| crate::fp8::Fp8::from_bits(code).to_field::<B>())
        .collect::<Vec<_>>();
    let indices = t.weights[0]
        .iter()
        .map(|v| alphabet.iter().position(|x| x == v).unwrap_or(0))
        .collect::<Vec<_>>();
    let member =
        mlp::fixed_table_circuit(&alphabet, &indices, &t.weights[0]).map_err(|_| Error::Mlp)?;
    b.merge(
        member.circuit,
        member.groups,
        &["embedding-fp8-code", "embedding"],
    )?;
    let nf = b.nodes["nf"].clone();
    let e = b.nodes["embedding"].clone();
    let logits = b.nodes["logits"].clone();
    let delta = b.nodes["g-logits"].clone();
    let gnf = b.nodes["g-nf"].clone();
    let gh = b.nodes["g-head-embedding"].clone();
    b.matmul(&nf, false, &e, true, &logits, 4, 4, 4);
    b.matmul(&delta, false, &e, false, &gnf, 4, 4, 4);
    b.matmul(&nf, true, &delta, false, &gh, 4, 4, 4);
    // One constrained token selector is reused for input gather AND repeated-token
    // gradient scatter. TinyV4 directcheck; scalableindexedcomponent is retained.
    let x = b.nodes["x0"].clone();
    let gx_values = (0..16)
        .map(|i| b.c.witness[b.nodes["g-x2"][i]] + b.c.witness[b.nodes["g-attention-input"][i]])
        .collect::<Vec<_>>();
    let gx = b.tensor("g-x0", &gx_values)?;
    for i in 0..16 {
        b.zero(vec![
            (gx[i], B::one()),
            (b.nodes["g-x2"][i], -B::one()),
            (b.nodes["g-attention-input"][i], -B::one()),
        ])
    }
    let mut selectors = Vec::new();
    for i in 0..4 {
        let id = t.tokens[i];
        let mut row = Vec::new();
        let mut sum = vec![(0, -B::one())];
        let mut token = vec![(ids[i], -B::one())];
        for v in 0..4 {
            let w = b.alloc(B::from(u64::from(id == B::from(v as u64))));
            b.c.assert_product(
                vec![(w, B::one())],
                vec![(w, B::one()), (0, -B::one())],
                vec![],
            );
            row.push(w);
            sum.push((w, B::one()));
            token.push((w, B::from(v as u64)))
        }
        b.zero(sum);
        b.zero(token);
        selectors.push(row)
    }
    for i in 0..4 {
        for d in 0..4 {
            let mut l = vec![(x[i * 4 + d], -B::one())];
            for v in 0..4 {
                let w = b.mul(selectors[i][v], e[v * 4 + d]);
                l.push((w, B::one()))
            }
            b.zero(l)
        }
    }
    let scatter = b.nodes["g-scatter"].clone();
    let total = b.nodes["g-embedding"].clone();
    for v in 0..4 {
        for d in 0..4 {
            let mut l = vec![(scatter[v * 4 + d], -B::one())];
            for i in 0..4 {
                let w = b.mul(selectors[i][v], gx[i * 4 + d]);
                l.push((w, B::one()))
            }
            b.zero(l);
            b.zero(vec![
                (total[v * 4 + d], B::one()),
                (scatter[v * 4 + d], -B::one()),
                (gh[d * 4 + v], -B::one()),
            ]);
        }
    }
    let mut groups = vec![("ordered-tokens".into(), ids)];
    for name in &weight_names {
        groups.push((format!("weight/{name}"), b.nodes[name].clone()));
    }
    for name in &weight_names {
        groups.push((
            format!("gradient/{name}"),
            b.nodes[&format!("g-{name}")].clone(),
        ));
    }
    groups.push(("scalar-loss".into(), b.nodes["loss"].clone()));

    // These are views of the very same forward/parameter/selector wires already
    // used above. No host-collected tensor and no additional free witness is
    // admitted as an authenticated numeric source.
    for name in &weight_names {
        forward_anchors.insert(format!("weight/{name}"), b.nodes[name].clone());
    }
    for (name, node) in [
        ("norm-attention/x", "x0"),
        ("norm-attention/r", "r-attention"),
        ("norm-mlp/x", "xc"),
        ("norm-mlp/r", "r-mlp"),
        ("norm-mlp/y", "n2"),
        ("norm-head/x", "x3"),
        ("norm-head/r", "r-head"),
        ("norm-head/y", "nf"),
        ("mlp/up", "up"),
        ("mlp/silu", "silu"),
        ("mlp/silu-prime", "silu-prime"),
        ("mlp/h-operand", "h-operand"),
        ("head/probabilities", "probabilities"),
    ] {
        forward_anchors.insert(name.into(), b.nodes[node].clone());
    }
    // Row-major [position,logical-token]. Reuse the original Boolean selectors
    // that bind hidden IDs, embedding gather and repeated-token scatter.
    forward_anchors.insert(
        "tokens/selectors".into(),
        selectors.into_iter().flatten().collect(),
    );
    Ok(Compiled {
        circuit: b.c,
        groups,
        nodes: b.nodes,
        forward_anchors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn shape_profile(trainable_gains: bool) -> Profile {
        Profile {
            attention: attention::Profile {
                sequence: 4,
                features: 4,
                n1_frac: 12,
                rope_out_frac: 17,
                v_pre_frac: 8,
                requant_frac: 12,
                attn_frac: 16,
                head_domain: true,
                rope: crate::rope::RopeConfig::llama(2, 2, 0),
            },
            mlp: mlp::Profile {
                sequence: 4,
                width: 4,
                ff: 2,
                gate_frac: 1,
                h_frac: 16,
                h_operand_frac: 0,
                h_block: crate::scale::operand_block(8),
                h_block_fracs: vec![0],
                x2_frac: 0,
                out_frac: 20,
                out_shift: 16,
                x3_frac: 20,
                private_h_scales: false,
            },
            norms: [norm::Profile {
                rows: 4,
                params: crate::stark::norm::RmsNormParams {
                    n_col: 2,
                    in_frac: 0,
                    r_frac: 12,
                    eps_magnitude: crate::stark::norm::RMSNORM_EPS_MAGNITUDE,
                    accuracy_bits: 8,
                },
                trainable_gains,
            }; 3],
            probability: probability::Profile {
                sequence: 4,
                logical_vocab: 4,
                storage_vocab: 4,
                config: crate::wide_exp::WideExpConfig {
                    digit_bits: 8,
                    num_digits: 4,
                    frac_bits: 8,
                    out_frac_bits: probability::EXP_FRAC,
                },
            },
            loss: loss::Profile {
                sequence: 4,
                vocab: 4,
                label_rule: super::super::token_binding_circuit::LabelRule::ShiftedNextToken,
            },
        }
    }
    #[test]
    fn complete_gain_extension_has_canonical_parameter_order_and_dummy_lengths() {
        for trainable in [false, true] {
            let p = shape_profile(trainable);
            p.validate().unwrap();
            let names = weight_names(&p);
            let lengths = weight_lengths(&p);
            assert_eq!(&names[..8], WEIGHT_NAMES);
            assert_eq!(&lengths[..8], WEIGHT_LENGTHS);
            assert_eq!(names.len(), if trainable { 11 } else { 8 });
            assert_eq!(
                lengths.iter().sum::<usize>(),
                if trainable { 116 } else { 104 }
            );
            if trainable {
                assert_eq!(&names[8..], NORM_GAIN_NAMES);
                assert_eq!(&lengths[8..], &[4; 3]);
            }
            let t = Trace::dummy(&p).unwrap();
            assert_eq!(t.weights.iter().map(Vec::len).collect::<Vec<_>>(), lengths);
            assert_eq!(
                t.gradients.iter().map(Vec::len).collect::<Vec<_>>(),
                lengths
            );
            for n in t.norms {
                assert_eq!(n.len(), if trainable { 7 } else { 5 });
                if trainable {
                    assert_eq!(n[5].len(), 4);
                    assert_eq!(n[6].len(), 4);
                }
            }
        }
        for mask in 1..7 {
            let mut p = shape_profile(false);
            for i in 0..3 {
                p.norms[i].trainable_gains = mask & (1 << i) != 0;
            }
            assert_eq!(p.validate(), Err(Error::Profile));
        }
    }
    #[test]
    #[ignore = "explicit declassified executor fixture replay"]
    fn replay_original_public_fixture() {
        let f = std::env::var("PRIVATE_STEP_FIXTURE").expect("public fixture stem");
        let raw = std::fs::read(format!("{f}.public-fixture.json")).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&raw).unwrap();
        let words = |v: &serde_json::Value| {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| B::from(x.as_u64().unwrap()))
                .collect::<Vec<_>>()
        };
        let arrays = |v: &serde_json::Value| {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| words(x))
                .collect::<Vec<_>>()
        };
        let t = Trace {
            tokens: words(&v["tokens"]),
            weights: arrays(&v["weights"]),
            gradients: arrays(&v["gradients"]),
            attention: arrays(&v["attention"]),
            mlp: arrays(&v["mlp"]),
            norms: v["norms"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| arrays(x))
                .collect::<Vec<_>>()
                .try_into()
                .ok()
                .unwrap(),
            logits: words(&v["logits"]),
            probabilities: words(&v["probabilities"]),
            logit_gradient: words(&v["logit_gradient"]),
            grad_normalized: words(&v["grad_normalized"]),
            head_gradient: words(&v["head_gradient"]),
            scatter: words(&v["scatter"]),
            scalar_loss: B::from(v["scalar_loss"].as_u64().unwrap()),
        };
        let p = super::super::step::statement_from_bytes(
            &std::fs::read(format!("{f}.profile.bin")).unwrap(),
        )
        .unwrap()
        .profile;
        let a = attention::compile(
            &p.attention,
            &t.attention.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        )
        .unwrap();
        eprintln!(
            "ATTENTION wires={} constraints={} result={:?}",
            a.circuit.witness.len(),
            a.circuit.gate_count(),
            a.circuit.check()
        );
        a.circuit.check().unwrap();
        let m = mlp::compile(&p.mlp, &t.mlp.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
        eprintln!(
            "MLP wires={} constraints={} result={:?}",
            m.circuit.witness.len(),
            m.circuit.gate_count(),
            m.circuit.check()
        );
        m.circuit.check().unwrap();
        for i in 0..3 {
            let n = norm::compile(
                &p.norms[i],
                &t.norms[i].iter().map(Vec::as_slice).collect::<Vec<_>>(),
            )
            .unwrap();
            eprintln!("NORM{i} {:?}", n.circuit.check());
            n.circuit.check().unwrap();
        }
        let c = compile(&p, &t).unwrap();
        eprintln!(
            "WHOLE wires={} constraints={} {:?}",
            c.circuit.witness.len(),
            c.circuit.gate_count(),
            c.circuit.check()
        );
        c.circuit.check().unwrap();
        let dummy = compile(&p, &Trace::dummy(&p).unwrap()).unwrap();
        assert_eq!(c.circuit.program, dummy.circuit.program);
        assert_eq!(c.groups, dummy.groups);
        if p.norms[0].trainable_gains {
            assert_eq!(c.groups.len(), 24);
            for name in NORM_GAIN_NAMES {
                for endpoint in [name.to_owned(), format!("g-{name}")] {
                    let w = c.nodes[&endpoint][0];
                    let mut changed = c.circuit.clone();
                    changed.witness[w] += B::one();
                    assert!(
                        changed.check().is_err(),
                        "unconstrained gain endpoint {endpoint}"
                    );
                }
            }
        }
    }
}
