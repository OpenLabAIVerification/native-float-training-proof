//! Optimizer-neutral adapter to the complete original forward/loss/backward
//! proof. Zero learning rate reserves its backward certificate; it asserts no
//! SGD update. The production SGD verifier is unchanged. The original training
//! transcript is public; AdamW's privacy is conditional on its disclosures.
use crate::adamw_native_private_pcs::{self as pp, FreshCommitment};
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E, challenge_goldilocks2};
use crate::gpu_pipeline::GpuPipeline;
use crate::hash_pcs::LigeroPcs;
use crate::matmul::EvalClaim;
use crate::resident::model::forward::ModelDims;
use crate::resident::model::train_sound as tr;
use crate::shard_bind::TokenOpening;
use crate::transcript::Transcript;
use ark_ff::{One, Zero};
use zkml_reduction::adamw_native_private_pcs::{self as pcs, Functional, Root};

pub const MATRIX_ROLES: [&str; 8] = [
    "embedding",
    "layer0/wq",
    "layer0/wo",
    "layer0/wk",
    "layer0/wv",
    "layer0/gate",
    "layer0/up",
    "layer0/down",
];
const DOMAIN: &[u8] = b"NATIVE-OPTIMIZER-NEUTRAL-TRAINING-v2\0";
const LINK_DOMAIN: &[u8] = b"OP3-NATIVE-TRAINING-ENDPOINTS-v1\0";
const LINK_CONTEXT: &[u8] = b"whole-forward-loss-backward-native-optimizer-endpoints";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Context,
    Mode,
    Root,
    Training,
    Endpoint,
    Opening,
}
/// Approved run/profile context and roots, in MATRIX_ROLES order. Both sets of
/// roots must be fixed BEFORE the full original prover draws any challenge.
///
/// `ExecutionProxyCarrier` deliberately uses the original training wrapper's
/// numerical master slots for already-rounded execution weights. The enclosing
/// AdamW verifier joins these slots to PROVED FP8 proxies, while the independent
/// raw-binary32 master commitments remain inside the optimizer statement. It
/// must never be described as equality of the raw master and its FP8 proxy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightBoundary {
    NumericalMasterF40,
    ExecutionProxyCarrier,
}
#[derive(Clone)]
pub struct Binding {
    pub dims: ModelDims,
    pub step: u64,
    pub context: Vec<u8>,
    pub weight_boundary: WeightBoundary,
    /// Approved raw W0 checkpoint identities, in the enclosing verifier's
    /// canonical chunk order. Empty in the legacy numerical-master mode.
    /// This fixes committed identity; it does not establish external provenance.
    pub initial_raw_masters: Vec<Root>,
    pub weights: Vec<Root>,
    pub gradients: Vec<Root>,
}
pub struct Proof {
    pub training: tr::TrainStepProof,
    pub endpoints: pcs::Proof,
}
/// Constructed only after the whole original proof AND endpoint joins verify.
pub struct Verified {
    masters: Vec<EvalClaim<E>>,
    gradients: Vec<EvalClaim<E>>,
}
impl Verified {
    pub fn master_claims(&self) -> &[EvalClaim<E>] {
        &self.masters
    }
    pub fn gradient_claims(&self) -> &[EvalClaim<E>] {
        &self.gradients
    }
}
fn logical_arities(d: ModelDims) -> Result<[usize; 8], Error> {
    if d.n_layers != 1
        || d.n_q_heads != 1
        || d.n_kv_heads != 1
        || d.n_dim_vars != d.n_model_vars
        || d.n_s_vars > 10
    {
        return Err(Error::Shape);
    }
    let e = d
        .n_vocab_vars
        .checked_add(d.n_model_vars)
        .ok_or(Error::Shape)?;
    let a = d
        .n_model_vars
        .checked_add(d.n_dim_vars)
        .ok_or(Error::Shape)?;
    let m = d
        .n_model_vars
        .checked_add(d.n_ff_vars)
        .ok_or(Error::Shape)?;
    if [e, a, m].iter().any(|&n| n > pcs::MAX_VARIABLES) {
        return Err(Error::Shape);
    }
    Ok([e, a, a, a, a, m, m, m])
}
impl Binding {
    pub fn validate(&self) -> Result<(), Error> {
        if self.context.is_empty() || self.context.len() > pcs::MAX_CONTEXT {
            return Err(Error::Context);
        }
        match self.weight_boundary {
            WeightBoundary::NumericalMasterF40 if !self.initial_raw_masters.is_empty() => {
                return Err(Error::Mode);
            }
            WeightBoundary::ExecutionProxyCarrier
                if self.initial_raw_masters.is_empty() || self.initial_raw_masters.len() > 128 =>
            {
                return Err(Error::Mode);
            }
            _ => {}
        }
        for root in &self.initial_raw_masters {
            if root.variables != pcs::MIN_VARIABLES {
                return Err(Error::Root);
            }
            pcs::geometry(root).map_err(|_| Error::Root)?;
        }
        let arities = logical_arities(self.dims)?;
        if self.weights.len() != 8 || self.gradients.len() != 8 {
            return Err(Error::Shape);
        }
        for ((w, g), n) in self.weights.iter().zip(&self.gradients).zip(arities) {
            for r in [w, g] {
                pcs::geometry(r).map_err(|_| Error::Root)?;
                if r.variables < n {
                    return Err(Error::Root);
                }
            }
        }
        Ok(())
    }
    pub fn transcript(&self) -> Result<Transcript, Error> {
        self.validate()?;
        let mut t = Transcript::new(DOMAIN);
        t.absorb_bytes(&(self.context.len() as u64).to_le_bytes());
        t.absorb_bytes(&self.context);
        t.absorb_bytes(&self.step.to_le_bytes());
        t.absorb_bytes(&[match self.weight_boundary {
            WeightBoundary::NumericalMasterF40 => 0,
            WeightBoundary::ExecutionProxyCarrier => 1,
        }]);
        t.absorb_bytes(&(self.initial_raw_masters.len() as u64).to_le_bytes());
        for root in &self.initial_raw_masters {
            t.absorb_bytes(&(root.variables as u64).to_le_bytes());
            t.absorb_bytes(&[u8::from(root.commitment.hide)]);
            t.absorb_bytes(&root.commitment.root);
        }
        for n in [
            self.dims.n_layers,
            self.dims.n_s_vars,
            self.dims.n_model_vars,
            self.dims.n_ff_vars,
            self.dims.n_dim_vars,
            self.dims.n_q_heads,
            self.dims.n_kv_heads,
            self.dims.n_vocab_vars,
        ] {
            t.absorb_bytes(&(n as u64).to_le_bytes());
        }
        t.absorb_bytes(&40u32.to_le_bytes());
        t.absorb_bytes(&20u32.to_le_bytes());
        for (i, role) in MATRIX_ROLES.iter().enumerate() {
            t.absorb_bytes(&(role.len() as u64).to_le_bytes());
            t.absorb_bytes(role.as_bytes());
            for (tag, r) in [(0u8, &self.weights[i]), (1u8, &self.gradients[i])] {
                t.absorb_bytes(&[tag]);
                t.absorb_bytes(&(r.variables as u64).to_le_bytes());
                t.absorb_bytes(&[u8::from(r.commitment.hide)]);
                t.absorb_bytes(&r.commitment.root);
            }
        }
        Ok(t)
    }
}
#[allow(clippy::too_many_arguments)]
fn check_mode(
    b: &Binding,
    d: ModelDims,
    step: u64,
    lr: B,
    lf: u32,
    mf: u32,
    sf: u32,
    next: bool,
    all: bool,
) -> Result<(), Error> {
    b.validate()?;
    if d != b.dims
        || step != b.step
        || !lr.is_zero()
        || lf != 0
        || mf != 40
        || sf != 20
        || next
        || !all
    {
        return Err(Error::Mode);
    }
    Ok(())
}
#[allow(clippy::too_many_arguments)]
pub fn prove_training(
    binding: &Binding,
    p: &mut GpuPipeline,
    pcs: &LigeroPcs,
    setup: &tr::TrainStepSetup<'_>,
    fwd: &tr::ForwardCapture,
    bwd: &[tr::LayerBwd],
    hb: &tr::HeadBwd,
    emb: &tr::Master<'_>,
    anchors: &tr::TrainStepProverAnchors<'_>,
    layers: &[tr::LayerMasters<'_>],
    c: &tr::TrainStepCommitments,
) -> Result<tr::TrainStepProof, Error> {
    if pcs.queries != LigeroPcs::shipped().queries {
        return Err(Error::Mode);
    }
    check_mode(
        binding,
        setup.dims,
        setup.step,
        setup.lr,
        0,
        setup.master_frac,
        setup.softmax_frac,
        c.next.is_some(),
        true,
    )?;
    if anchors.next.is_some() {
        return Err(Error::Mode);
    }
    let mut t = binding.transcript()?;
    let (_, proof) = tr::prove_train_step_sound(
        p,
        pcs,
        setup,
        fwd,
        bwd,
        hb,
        emb,
        anchors,
        layers,
        c,
        tr::Joins::ALL,
        &mut t,
    );
    Ok(proof)
}
fn extract(proof: &tr::TrainStepProof, v: &tr::TrainStepClaims) -> Result<Verified, Error> {
    if proof.layers.len() != 1
        || v.layer_masters.len() != 1
        || !v.forward_open.is_empty()
        || v.x0.is_none()
    {
        return Err(Error::Endpoint);
    }
    let emb = v.emb_master.first().ok_or(Error::Endpoint)?.clone();
    let mut gradients = vec![EvalClaim {
        point: emb.point.clone(),
        value: proof.embed.sgd.grad_w_at + proof.head.sgd.grad_w_at,
    }];
    let mut masters = vec![emb];
    let lp = &proof.layers[0];
    if v.layer_masters[0].len() != 7
        || lp.sgd_wq.len() != 1
        || lp.sgd_wo.len() != 1
        || lp.sgd_wk.len() != 1
        || lp.sgd_wv.len() != 1
    {
        return Err(Error::Endpoint);
    }
    let values = [
        lp.sgd_wq[0].grad_w_at,
        lp.sgd_wo[0].grad_w_at,
        lp.sgd_wk[0].grad_w_at,
        lp.sgd_wv[0].grad_w_at,
        lp.sgd_gate.grad_w_at,
        lp.sgd_up.grad_w_at,
        lp.sgd_down.grad_w_at,
    ];
    for (list, value) in v.layer_masters[0].iter().zip(values) {
        let m = list.last().ok_or(Error::Endpoint)?.clone();
        gradients.push(EvalClaim {
            point: m.point.clone(),
            value,
        });
        masters.push(m);
    }
    Ok(Verified { masters, gradients })
}
fn verify_training(
    binding: &Binding,
    pcs: &LigeroPcs,
    c: &tr::TrainStepCommitments,
    public: &tr::TrainStepPublic<'_>,
    tokens: &TokenOpening<'_>,
    proof: &tr::TrainStepProof,
) -> Result<(Verified, Transcript), Error> {
    if pcs.queries != LigeroPcs::shipped().queries {
        return Err(Error::Mode);
    }
    check_mode(
        binding,
        public.dims,
        public.step,
        public.lr,
        public.lr_frac,
        public.master_frac,
        public.softmax_frac,
        c.next.is_some(),
        public.joins.is_all(),
    )?;
    let mut t = binding.transcript()?;
    let policy = tr::VerifyPolicy {
        require_all_joins: true,
        require_wellformed_lr: false,
        require_chain: false,
    };
    let v = tr::verify_train_step_sound_with_policy(pcs, c, public, tokens, &mut t, proof, policy)
        .ok_or(Error::Training)?;
    let claims = extract(proof, &v)?;
    if claims
        .masters
        .iter()
        .zip(&claims.gradients)
        .zip(logical_arities(binding.dims)?)
        .any(|((m, g), n)| m.point.len() != n || g.point.len() != n)
    {
        return Err(Error::Endpoint);
    }
    Ok((claims, t))
}
fn aggregate(
    binding: &Binding,
    claims: &Verified,
    t: &mut Transcript,
) -> Result<(Vec<Root>, Vec<Functional>, E), Error> {
    t.absorb_bytes(LINK_DOMAIN);
    for (m, g) in claims.masters.iter().zip(&claims.gradients) {
        for c in [m, g] {
            t.absorb_bytes(&(c.point.len() as u64).to_le_bytes());
            t.absorb_ext_slice(&c.point);
            t.absorb_ext_slice(&[c.value]);
        }
    }
    let k = loop {
        let k = challenge_goldilocks2(t);
        if !k.is_zero() {
            break k;
        }
    };
    let mut power = E::one();
    let mut expected = E::zero();
    let mut roots = Vec::with_capacity(16);
    let mut forms = Vec::with_capacity(16);
    for i in 0..8 {
        for (r, c) in [
            (&binding.weights[i], &claims.masters[i]),
            (&binding.gradients[i], &claims.gradients[i]),
        ] {
            let mut point = c.point.clone();
            point.resize(r.variables, E::zero());
            let mut f = pcs::mle_functional(r, &point).map_err(|_| Error::Root)?;
            for x in &mut f.column {
                *x *= power;
            }
            expected += power * c.value;
            power *= k;
            roots.push(r.clone());
            forms.push(f);
        }
    }
    Ok((roots, forms, expected))
}
pub(crate) fn same_root(a: &Root, b: &Root) -> bool {
    a.variables == b.variables
        && a.commitment.hide == b.commitment.hide
        && a.commitment.root == b.commitment.root
}
/// Require the caller's fixed raw checkpoint manifest on BOTH training steps.
/// The caller is responsible for obtaining that manifest independently. This
/// function authenticates committed identity, not a checkpoint's origin.
pub(crate) fn require_execution_carriers(
    first: &Binding,
    second: &Binding,
    expected_initial_raw: &[Root],
) -> Result<(), Error> {
    first.validate()?;
    second.validate()?;
    if first.weight_boundary != WeightBoundary::ExecutionProxyCarrier
        || second.weight_boundary != WeightBoundary::ExecutionProxyCarrier
        || expected_initial_raw.is_empty()
        || [first, second].iter().any(|binding| {
            binding.initial_raw_masters.len() != expected_initial_raw.len()
                || binding
                    .initial_raw_masters
                    .iter()
                    .zip(expected_initial_raw)
                    .any(|(actual, expected)| !same_root(actual, expected))
        })
    {
        return Err(Error::Mode);
    }
    Ok(())
}
/// Replays the complete original verifier before it authenticates any endpoint.
#[allow(clippy::too_many_arguments)]
pub fn prove_endpoints(
    binding: &Binding,
    pcs: &LigeroPcs,
    c: &tr::TrainStepCommitments,
    public: &tr::TrainStepPublic<'_>,
    tokens: &TokenOpening<'_>,
    training: &tr::TrainStepProof,
    weights: &[&FreshCommitment],
    gradients: &[&FreshCommitment],
) -> Result<pcs::Proof, Error> {
    if weights.len() != 8 || gradients.len() != 8 {
        return Err(Error::Shape);
    }
    let (claims, mut t) = verify_training(binding, pcs, c, public, tokens, training)?;
    let (roots, forms, expected) = aggregate(binding, &claims, &mut t)?;
    let mut states = Vec::with_capacity(16);
    for i in 0..8 {
        if !same_root(&weights[i].public_root(), &roots[2 * i])
            || !same_root(&gradients[i].public_root(), &roots[2 * i + 1])
        {
            return Err(Error::Root);
        }
        states.push(weights[i]);
        states.push(gradients[i]);
    }
    let (value, proof) =
        pp::prove(&states, &forms, LINK_CONTEXT, &mut t).map_err(|_| Error::Opening)?;
    if value != expected {
        return Err(Error::Endpoint);
    }
    Ok(proof)
}
pub fn verify(
    binding: &Binding,
    pcs: &LigeroPcs,
    c: &tr::TrainStepCommitments,
    public: &tr::TrainStepPublic<'_>,
    tokens: &TokenOpening<'_>,
    proof: &Proof,
) -> Result<Verified, Error> {
    let (claims, mut t) = verify_training(binding, pcs, c, public, tokens, &proof.training)?;
    let (roots, forms, expected) = aggregate(binding, &claims, &mut t)?;
    pcs::verify(
        &roots,
        &forms,
        expected,
        LINK_CONTEXT,
        &proof.endpoints,
        &mut t,
    )
    .map_err(|_| Error::Opening)?;
    Ok(claims)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn binding() -> Binding {
        let rs: Vec<_> = (0..16)
            .map(|i| Root {
                commitment: zkml_reduction::hash_pcs::LigeroCommitment::with_hiding([i; 32], true),
                variables: pcs::MIN_VARIABLES,
            })
            .collect();
        Binding {
            dims: ModelDims {
                n_layers: 1,
                n_s_vars: 2,
                n_model_vars: 2,
                n_ff_vars: 1,
                n_dim_vars: 2,
                n_q_heads: 1,
                n_kv_heads: 1,
                n_vocab_vars: 2,
            },
            step: 0,
            context: b"approved-test-profile-run".to_vec(),
            weight_boundary: WeightBoundary::NumericalMasterF40,
            initial_raw_masters: vec![],
            weights: rs[..8].to_vec(),
            gradients: rs[8..].to_vec(),
        }
    }
    #[test]
    fn adamw_native_training_roots_bind_before_challenges() {
        let b = binding();
        let d = b.transcript().unwrap().digest();
        for i in 0..7 {
            let mut x = b.clone();
            match i {
                0 => x.weights.swap(1, 2),
                1 => x.gradients[0].commitment.root[0] ^= 1,
                2 => x.step += 1,
                3 => x.context.push(1),
                4 => x.dims.n_s_vars += 1,
                5 => x.weights[0].variables += 1,
                _ => {
                    x.weight_boundary = WeightBoundary::ExecutionProxyCarrier;
                    x.initial_raw_masters = vec![x.weights[0].clone()];
                }
            }
            assert_ne!(d, x.transcript().unwrap().digest());
        }
    }
    #[test]
    fn execution_carrier_manifest_is_bound_ordered_and_required_on_both_steps() {
        let mut first = binding();
        first.weight_boundary = WeightBoundary::ExecutionProxyCarrier;
        first.initial_raw_masters = vec![first.weights[0].clone(), first.weights[1].clone()];
        let mut second = first.clone();
        second.step = 1;
        let expected = first.initial_raw_masters.clone();
        require_execution_carriers(&first, &second, &expected).unwrap();
        let digest = first.transcript().unwrap().digest();
        let mut swapped = first.clone();
        swapped.initial_raw_masters.swap(0, 1);
        assert_ne!(digest, swapped.transcript().unwrap().digest());
        assert!(require_execution_carriers(&swapped, &second, &expected).is_err());
        assert!(require_execution_carriers(&first, &swapped, &expected).is_err());
        let mut altered_expected = expected.clone();
        altered_expected[0].commitment.root[0] ^= 1;
        assert!(require_execution_carriers(&first, &second, &altered_expected).is_err());
        let mut absent = second.clone();
        absent.initial_raw_masters.clear();
        assert!(require_execution_carriers(&first, &absent, &expected).is_err());
        let mut legacy = second;
        legacy.weight_boundary = WeightBoundary::NumericalMasterF40;
        legacy.initial_raw_masters.clear();
        assert!(require_execution_carriers(&first, &legacy, &expected).is_err());
    }
    #[test]
    fn adamw_native_training_neutral_mode_is_explicit() {
        let b = binding();
        let f = |lr, lf, mf, sf, n, j| check_mode(&b, b.dims, b.step, lr, lf, mf, sf, n, j);
        assert_eq!(f(B::zero(), 0, 40, 20, false, true), Ok(()));
        for r in [
            f(B::one(), 0, 40, 20, false, true),
            f(B::zero(), 1, 40, 20, false, true),
            f(B::zero(), 0, 20, 20, false, true),
            f(B::zero(), 0, 40, 19, false, true),
            f(B::zero(), 0, 40, 20, true, true),
            f(B::zero(), 0, 40, 20, false, false),
        ] {
            assert_eq!(r, Err(Error::Mode));
        }
    }
    #[test]
    fn adamw_native_training_scope_and_hiding_are_checked() {
        let b = binding();
        assert_eq!(logical_arities(b.dims).unwrap(), [4, 4, 4, 4, 4, 3, 3, 3]);
        assert_eq!(
            logical_arities(b.dims)
                .unwrap()
                .iter()
                .map(|n| 1usize << n)
                .sum::<usize>(),
            104
        );
        let mut x = b.clone();
        x.dims.n_layers = 2;
        assert_eq!(x.validate(), Err(Error::Shape));
        let mut x = b.clone();
        x.weights.pop();
        assert_eq!(x.validate(), Err(Error::Shape));
        let mut x = b.clone();
        x.context.clear();
        assert_eq!(x.validate(), Err(Error::Context));
        let mut x = b.clone();
        x.gradients[0].commitment.hide = false;
        assert_eq!(x.validate(), Err(Error::Root));
    }
    #[test]
    fn adamw_native_training_endpoint_batch_is_claim_bound() {
        let b = binding();
        let arities = logical_arities(b.dims).unwrap();
        let claims = Verified {
            masters: arities
                .iter()
                .map(|&n| EvalClaim {
                    point: vec![E::from(3u64); n],
                    value: E::from(5u64),
                })
                .collect(),
            gradients: arities
                .iter()
                .map(|&n| EvalClaim {
                    point: vec![E::from(7u64); n],
                    value: E::from(11u64),
                })
                .collect(),
        };
        let (_, forms, c) = aggregate(&b, &claims, &mut b.transcript().unwrap()).unwrap();
        assert_eq!(forms.len(), 16);
        let mut changed = claims;
        changed.gradients[0].value += E::one();
        let (_, forms2, c2) = aggregate(&b, &changed, &mut b.transcript().unwrap()).unwrap();
        assert_ne!(forms, forms2);
        assert_ne!(c, c2);
    }
}

#[cfg(test)]
pub(crate) mod actual_original_driver {
    use super::*;
    use crate::fp8::Fp8;
    use crate::hash_pcs::{MultilinearPcs, MultilinearPcsProve};
    use crate::lookup::Table;
    use zkml_reduction::resident::model::exponents::LayerLeafFracs;
    use crate::rope::RopeConfig;
    use ark_ff::PrimeField;
    pub(crate) struct Fixture {
        pub(crate) dims: ModelDims,
        pub(crate) layers: Vec<tr::LayerFp8>,
        pub(crate) emb: Vec<Fp8>,
        pub(crate) ids: Vec<usize>,
        pub(crate) x0: Vec<B>,
        pub(crate) rope: RopeConfig,
        pub(crate) wides: Vec<Vec<B>>,
        pub(crate) step: u64,
    }
    impl Fixture {
        pub(crate) fn initial() -> Self {
            let dims = ModelDims {
                n_layers: 1,
                n_s_vars: 2,
                n_model_vars: 2,
                n_ff_vars: 1,
                n_dim_vars: 2,
                n_q_heads: 1,
                n_kv_heads: 1,
                n_vocab_vars: 2,
            };
            let mk = |n: usize, seed: usize| -> Vec<Fp8> {
                (0..n)
                    .map(|i| Fp8::quantize(0.0625 * 2f64.powi(((i + seed) % 2) as i32)))
                    .collect()
            };
            let table = crate::resident::mlp::sound::silu_public_table::<Fp8>();
            let lf = tr::LayerFp8 {
                wq: vec![mk(16, 1)],
                wo: vec![mk(16, 2)],
                wk: vec![mk(16, 3)],
                wv: vec![mk(16, 4)],
                wgate: mk(8, 5),
                wup: mk(8, 6),
                wdown: mk(8, 7),
                silu_table: table,
            };
            let emb: Vec<_> = (0..16)
                .map(|i| Fp8::quantize(0.0625 * 2f64.powi(((i / 4 + i + 99) % 3) as i32)))
                .collect();
            let mut wides = vec![emb.iter().map(|q| q.to_field::<B>()).collect()];
            for w in [
                &lf.wq[0], &lf.wo[0], &lf.wk[0], &lf.wv[0], &lf.wgate, &lf.wup, &lf.wdown,
            ] {
                wides.push(w.iter().map(|q| q.to_field::<B>()).collect());
            }
            let mut f = Self {
                dims,
                layers: vec![lf],
                emb,
                ids: vec![1, 0, 3, 2],
                x0: vec![],
                rope: RopeConfig::llama(2, 2, 0),
                wides,
                step: 0,
            };
            f.gather();
            f
        }
        fn gather(&mut self) {
            self.x0.clear();
            for &t in &self.ids {
                for k in 0..4 {
                    self.x0.push(self.emb[t * 4 + k].to_field::<B>());
                }
            }
        }
        pub(crate) fn from_wides(previous: &Self, wides: Vec<Vec<B>>, step: u64) -> Self {
            assert_eq!(wides.len(), 8);
            let shadows: Vec<_> = wides
                .iter()
                .map(|w| tr::master_shadow(w, 40).expect("updated master exact F40 domain"))
                .collect();
            let lf = tr::LayerFp8 {
                wq: vec![shadows[1].clone()],
                wo: vec![shadows[2].clone()],
                wk: vec![shadows[3].clone()],
                wv: vec![shadows[4].clone()],
                wgate: shadows[5].clone(),
                wup: shadows[6].clone(),
                wdown: shadows[7].clone(),
                silu_table: previous.layers[0].silu_table.clone(),
            };
            let mut f = Self {
                dims: previous.dims,
                layers: vec![lf],
                emb: shadows[0].clone(),
                ids: previous.ids.clone(),
                x0: vec![],
                rope: RopeConfig::llama(2, 2, 0),
                wides,
                step,
            };
            f.gather();
            f
        }
        pub(crate) fn setup(&self) -> tr::TrainStepSetup<'_> {
            tr::TrainStepSetup {
                dims: self.dims,
                x0: &self.x0,
                x0_frac: tr::activation_frac(&self.x0),
                step: self.step,
                tokens: TokenOpening::new(&self.ids, [0x5a; 32]),
                layers: &self.layers,
                emb_fp8: &self.emb,
                rope_cfg: &self.rope,
                lr: B::zero(),
                master_frac: 40,
                softmax_frac: 20,
                accuracy_bits: crate::stark::norm::RSQRT_ACCURACY_BITS,
                row_scale_bits: tr::TARGET_SCALE_BITS,
            }
        }
    }
    pub(crate) struct Prepared {
        pub(crate) p: GpuPipeline,
        pub(crate) fwd: tr::ForwardCapture,
        pub(crate) hb: tr::HeadBwd,
        pub(crate) bwd: Vec<tr::LayerBwd>,
        pub(crate) gradients: Vec<Vec<B>>,
        pub(crate) derivatives: Vec<Table<B>>,
        pub(crate) leaves: Vec<LayerLeafFracs>,
        pub(crate) spec: tr::TrainSiluSpec,
    }
    pub(crate) fn prepare(f: &Fixture) -> Prepared {
        let mut p = GpuPipeline::new();
        let setup = f.setup();
        let fwd = tr::derive_row_scales(&mut p, &setup);
        let hb = tr::head_backward(&fwd, &tr::unembed_field(&f.emb, f.dims), &f.ids, f.dims, 20);
        let spec = tr::TrainSiluSpec {
            format: zkml_verifier::model_statement::SILU_FORMAT_FP8,
            idx: tr::model_silu_index_spec(&fwd.caps),
        };
        let sp = spec.derivative().unwrap();
        let bwd = tr::model_backward(&mut p, &setup, &fwd, &hb.grad_x_final, &*sp);
        let gx = p.upload_base(&bwd[0].grad_x_h);
        let ge =
            crate::resident::embed_scatter_sound::scatter_grad_emb(&mut p, &gx, &f.ids, 2, 2, 2);
        let mut tied = p.materialize(&ge);
        for v in 0..4 {
            for k in 0..4 {
                tied[v * 4 + k] += hb.grad_w_unemb[k * 4 + v];
            }
        }
        let lb = &bwd[0];
        let mut gradients = vec![
            tied,
            lb.attn_out.grad_wq[0].clone(),
            lb.attn_out.grad_wo[0].clone(),
            lb.attn_out.grad_wk[0].clone(),
            lb.attn_out.grad_wv[0].clone(),
        ];
        for x in [&lb.mlp.grad_wgate, &lb.mlp.grad_wup, &lb.mlp.grad_wdown] {
            gradients.push(p.materialize(x));
        }
        let derivatives = bwd.iter().map(|b| b.mlp.deriv_table.clone()).collect();
        let leaves = f.layers.iter().map(tr::layer_fp8_leaf_fracs).collect();
        Prepared {
            p,
            fwd,
            hb,
            bwd,
            gradients,
            derivatives,
            leaves,
            spec,
        }
    }
    pub(crate) struct Run {
        pub(crate) proof: Proof,
        pub(crate) commitments: tr::TrainStepCommitments,
        pub(crate) fwd: tr::ForwardCapture,
        pub(crate) hb: tr::HeadBwd,
        pub(crate) derivatives: Vec<Table<B>>,
        pub(crate) leaves: Vec<LayerLeafFracs>,
        pub(crate) spec: tr::TrainSiluSpec,
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn public<'a>(
        f: &'a Fixture,
        fwd: &'a tr::ForwardCapture,
        hb: &'a tr::HeadBwd,
        derivatives: &'a [Table<B>],
        leaves: &'a [LayerLeafFracs],
        fs: &'a dyn Fn(B) -> B,
        sp: &'a dyn Fn(B) -> B,
    ) -> tr::TrainStepPublic<'a> {
        tr::TrainStepPublic {
            dims: f.dims,
            lr: B::zero(),
            lr_frac: 0,
            master_frac: 40,
            softmax_frac: 20,
            x0_frac: tr::activation_frac(&f.x0),
            step: f.step,
            tokens: TokenOpening::new(&f.ids, [0x5a; 32]).commitment(f.step),
            layers: tr::TrainLayerView::of_captures(&fwd.caps),
            attn_rms: &fwd.attn_rms,
            mlp_rms: &fwd.mlp_rms,
            head_rms: fwd.head_rms,
            deriv_tables: derivatives,
            silu_spec: fs,
            silu_prime_spec: sp,
            sum_exp_int: &hb.sum_exp_int,
            sum_exp_field: &hb.sum_exp_field,
            head_tables: &hb.tables,
            leaves,
            rope_cfg: &f.rope,
            joins: tr::Joins::ALL,
        }
    }
    pub(crate) fn produce(
        f: &Fixture,
        prepared: Prepared,
        binding: &Binding,
        ws: &[&FreshCommitment],
        gs: &[&FreshCommitment],
    ) -> Run {
        let Prepared {
            mut p,
            fwd,
            hb,
            bwd,
            gradients: _,
            derivatives,
            leaves,
            spec,
        } = prepared;
        let pcs = LigeroPcs::shipped();
        let setup = f.setup();
        let lf = &f.layers[0];
        let emb = tr::master_from_wide(&pcs, f.wides[0].clone(), &f.emb, 4);
        let layer = tr::LayerMasters {
            wq: vec![tr::master_from_wide(&pcs, f.wides[1].clone(), &lf.wq[0], 4)],
            wo: vec![tr::master_from_wide(&pcs, f.wides[2].clone(), &lf.wo[0], 4)],
            wk: vec![tr::master_from_wide(&pcs, f.wides[3].clone(), &lf.wk[0], 4)],
            wv: vec![tr::master_from_wide(&pcs, f.wides[4].clone(), &lf.wv[0], 4)],
            gate: tr::master_from_wide(&pcs, f.wides[5].clone(), &lf.wgate, 3),
            up: tr::master_from_wide(&pcs, f.wides[6].clone(), &lf.wup, 3),
            down: tr::master_from_wide(&pcs, f.wides[7].clone(), &lf.wdown, 3),
        };
        let layers = vec![layer];
        let (xfp, xfc) = MultilinearPcs::<B>::commit(&pcs, &fwd.x_final, 4);
        let (x0p, x0c) = MultilinearPcs::<B>::commit(&pcs, &f.x0, 4);
        let commitments = tr::TrainStepCommitments {
            emb: emb.c.clone(),
            x_final: xfc,
            x0: Some(x0c),
            layers: layers.iter().map(|l| l.commitments()).collect(),
            next: None,
        };
        let anchors = tr::TrainStepProverAnchors {
            x_final: &xfp,
            x0: &x0p,
            next: None,
        };
        let training = prove_training(
            binding,
            &mut p,
            &pcs,
            &setup,
            &fwd,
            &bwd,
            &hb,
            &emb,
            &anchors,
            &layers,
            &commitments,
        )
        .expect("complete original optimizer-neutral training proof");
        let endpoints = {
            let fs = spec.forward().unwrap();
            let sp = spec.derivative().unwrap();
            let pb = public(f, &fwd, &hb, &derivatives, &leaves, &*fs, &*sp);
            prove_endpoints(
                binding,
                &pcs,
                &commitments,
                &pb,
                &setup.tokens,
                &training,
                ws,
                gs,
            )
            .expect("actual complete-training native endpoint join")
        };
        Run {
            proof: Proof {
                training,
                endpoints,
            },
            commitments,
            fwd,
            hb,
            derivatives,
            leaves,
            spec,
        }
    }
    pub(crate) fn verify_run(f: &Fixture, r: &Run, b: &Binding) -> Result<Verified, Error> {
        let fs = r.spec.forward().unwrap();
        let sp = r.spec.derivative().unwrap();
        let pb = public(f, &r.fwd, &r.hb, &r.derivatives, &r.leaves, &*fs, &*sp);
        verify(
            b,
            &LigeroPcs::shipped(),
            &r.commitments,
            &pb,
            &TokenOpening::new(&f.ids, [0x5a; 32]),
            &r.proof,
        )
    }
    pub(crate) fn roots(values: &[Vec<B>]) -> Vec<FreshCommitment> {
        values
            .iter()
            .map(|v| FreshCommitment::commit(v).unwrap())
            .collect()
    }
    pub(crate) fn binding_for(
        f: &Fixture,
        w: &[FreshCommitment],
        g: &[FreshCommitment],
    ) -> Binding {
        Binding {
            dims: f.dims,
            step: f.step,
            context: b"original-S4-all-eight-matrix-endpoints-v1".to_vec(),
            weight_boundary: WeightBoundary::NumericalMasterF40,
            initial_raw_masters: vec![],
            weights: w.iter().map(FreshCommitment::public_root).collect(),
            gradients: g.iter().map(FreshCommitment::public_root).collect(),
        }
    }
    #[test]
    #[ignore = "explicit full original S4 training plus all eight native matrix endpoints"]
    fn adamw_native_training_accepts_complete_original_producer() {
        let f = Fixture::initial();
        let p = prepare(&f);
        let ws = roots(&f.wides);
        let gs = roots(&p.gradients);
        let b = binding_for(&f, &ws, &gs);
        let wrefs: Vec<_> = ws.iter().collect();
        let grefs: Vec<_> = gs.iter().collect();
        let mut run = produce(&f, p, &b, &wrefs, &grefs);
        let verified =
            verify_run(&f, &run, &b).expect("whole original proof plus 16 endpoint roots");
        assert_eq!(verified.master_claims().len(), 8);
        assert_eq!(verified.gradient_claims().len(), 8);
        let mut bad = b.clone();
        bad.gradients[0].commitment.root[0] ^= 1;
        assert!(verify_run(&f, &run, &bad).is_err());
        let mut bad = b.clone();
        bad.context.push(1);
        assert!(verify_run(&f, &run, &bad).is_err());
        run.proof.training.head.sgd.grad_w_at += E::one();
        assert!(verify_run(&f, &run, &b).is_err());
        println!(
            "ORIGINAL_COMPLETE_TRAINING {}",
            serde_json::json!({"sequence":4,"matrix_parameters":104,"matrix_tensors":8,"whole_original_forward_loss_backward_verified":true,"native_endpoint_roots":16,"adamw_update_proved":false,"privacy_of_original_training_claimed":false,"rejections":3})
        );
    }
    #[test]
    #[ignore = "explicit original executor to SSA gradient-conversion probe; not a proof"]
    fn original_gradient_conversion_uses_the_active_ssa_numerical_rules() {
        use zkml_reduction::adamw_ssa::native_numeric::decode_public_dyadic;
        use zkml_reduction::adamw_ssa::native_optimizer::binary32_to_gradient_f20;
        let p = prepare(&Fixture::initial());
        let mut rows = vec![];
        for (role, gradients) in MATRIX_ROLES.iter().zip(&p.gradients) {
            let mut changed_by_fp32_rounding = 0;
            let mut max_abs = 0f64;
            for value in gradients {
                let source = value.into_bigint().0[0];
                let decoded = decode_public_dyadic(source, 20)
                    .expect("original source in the declared centered F20 domain");
                let rounded = binary32_to_gradient_f20(decoded.fp32_bits)
                    .expect("rounded FP32 gradient has the exact F20 boundary image");
                changed_by_fp32_rounding += usize::from(rounded != source);
                max_abs = max_abs.max(f32::from_bits(decoded.fp32_bits).abs() as f64);
            }
            rows.push(serde_json::json!({
                "role": role,
                "parameters": gradients.len(),
                "rounded_f20_max_abs": max_abs,
                "changed_by_fp32_rounding": changed_by_fp32_rounding,
            }));
        }
        println!(
            "ORIGINAL_SSA_GRADIENT_CONVERSION_PROBE {}",
            serde_json::json!({
                "sequence": 4,
                "parameters": 104,
                "executor_only": true,
                "proof_generated": false,
                "numerical_rules": "active SSA centered-F20 source to FP32 and exact-F20 gradient boundary",
                "rows": rows,
            })
        );
    }
}
