//! Host construction of the masked Nano embedding-scatter bridge.

use ark_ff::{Field, One, Zero};

use zkml_reduction::fasr_next::field::{B, ChallengeField};
use zkml_reduction::fasr_next::fs::absorb_ext;
use zkml_reduction::fasr_next::tags::{MSC_EPS, MSC_MU_T, SC_CH, SC_ROUND};
use zkml_reduction::goldilocks::{Ext as E, lift};
use zkml_reduction::resident::reduce::masked_arm::{interp_nodes, kappa};
use zkml_reduction::tv::b3_gemm_ver::{block_value, home_value, pow2_e};
use zkml_reduction::tv::b3_gradient_bridge::{
    SCATTER_CHANNEL_LOG, SCATTER_TILE_LOG, scatter_chain,
};
use zkml_reduction::tv::b3_scatter_bridge::{
    B3ScatterProof, SCATTER_MASK_EXP_LOG, SCATTER_RAISED_ROUNDS, SCATTER_ROUND_BLOCK,
    SCATTER_ROUND_DEGREE, SCATTER_ROUNDS, ScatterClaims, absorb_scatter_output, scatter_weights,
    verify_scatter,
};
use zkml_reduction::tv::head_bwd_oracle::OHeadBwdLayout;
use zkml_reduction::wipe::SecretVec;

use super::b3_gemm_gpu::CastOperand;

pub const SCATTER_MASK_DRAWS: usize = SCATTER_ROUNDS * SCATTER_ROUND_BLOCK + 3 * 4;

pub struct ScatterMasks {
    rounds: SecretVec<B>,
    homes: SecretVec<[B; 4]>,
}

impl ScatterMasks {
    pub fn from_fn(mut draw: impl FnMut() -> B) -> Result<Self, String> {
        let rounds = SecretVec::new(
            (0..SCATTER_ROUNDS * SCATTER_ROUND_BLOCK)
                .map(|_| draw())
                .collect(),
        );
        let homes = SecretVec::new((0..3).map(|_| std::array::from_fn(|_| draw())).collect());
        Ok(Self { rounds, homes })
    }

    pub fn br14_words(&self) -> &[B] {
        &self.rounds
    }

    pub fn br14_home(&self) -> &[B; 4] {
        &self.homes[0]
    }

    pub fn head_homes(&self) -> &[[B; 4]; 2] {
        self.homes[1..].try_into().expect("two H6 mask homes")
    }

    fn round(&self, r: usize, x: E) -> E {
        let first = r * SCATTER_ROUND_BLOCK;
        block_value(
            &self.rounds[first..first + SCATTER_ROUND_BLOCK],
            SCATTER_MASK_EXP_LOG,
            x,
        )
    }
}

fn affine_pair(evals: &[E], at: usize, x: E) -> E {
    evals[at] + (evals[at + 1] - evals[at]) * x
}

fn fold(table: &mut [E], variables: usize, point: E, shift: E) {
    for i in 0..1 << (variables - 1) {
        table[i] = affine_pair(table, 2 * i, point) + shift;
    }
}

/// Computes the sum in H6's [channel, position] order. The verifier also
/// opens the output on the separate, feature-major BR14 commitment.
pub fn prove_scatter(
    context: &[u8; 32],
    br14_root: &[u8; 32],
    head_roots: &[[u8; 32]; 2],
    tokens: &[u32],
    head: &OHeadBwdLayout,
    h6: &CastOperand,
    masks: &ScatterMasks,
) -> Result<(B3ScatterProof, ScatterClaims), String> {
    if h6.m0.len() != 1 << SCATTER_ROUNDS
        || h6.tmul.len() != 1 << (SCATTER_ROUNDS - SCATTER_TILE_LOG)
    {
        return Err(format!(
            "Nano embedding scatter: invalid H6 cast shape (expected {SCATTER_CHANNEL_LOG} channel bits)"
        ));
    }
    let (mut chain, output_point, lambda) =
        scatter_chain(context, br14_root, head_roots).map_err(|e| e.why)?;
    let (position, channel) = scatter_weights(tokens, &output_point).map_err(|e| e.why)?;

    let mut mask_weights: Vec<E> = channel
        .iter()
        .flat_map(|&w| position.iter().map(move |&p| w * p))
        .collect();
    let mut m0 = SecretVec::new(h6.m0.iter().copied().map(lift).collect());
    let mut tmul = SecretVec::new(
        (0..h6.m0.len())
            .map(|i| lift(h6.tmul[i >> SCATTER_TILE_LOG]))
            .collect(),
    );

    let out_pad = lambda * home_value(masks.br14_home());
    let head_pads = masks.head_homes().map(|home| home_value(&home));
    let raw: E = mask_weights
        .iter()
        .zip(m0.iter())
        .zip(tmul.iter())
        .map(|((&w, &m), &t)| w * m * t)
        .sum();
    let value = raw + out_pad;
    absorb_scatter_output(&mut chain, tokens, value);

    let mask_sums: SecretVec<E> = SecretVec::new(
        (0..SCATTER_ROUNDS)
            .map(|j| masks.round(j, E::zero()) + masks.round(j, E::one()))
            .collect(),
    );
    let mu_t = pow2_e(SCATTER_ROUNDS - 1) * mask_sums.iter().copied().sum::<E>();
    absorb_ext(&mut chain, MSC_MU_T, &[mu_t]);
    let eps = E::challenge(&mut chain, MSC_EPS);
    if eps.is_zero() {
        return Err("Nano embedding scatter: zero sumcheck coefficient".into());
    }

    let mut rounds = Vec::with_capacity(SCATTER_ROUNDS);
    let mut expected = eps * value + mu_t;
    let mut prefix = E::zero();
    let inv_two = pow2_e(1)
        .inverse()
        .ok_or("noninvertible field characteristic")?;
    // Allocate the constant output pad uniformly across the Boolean cube.
    let mut out_per_round = out_pad;
    for r in 0..SCATTER_ROUNDS {
        let remaining = SCATTER_ROUNDS - r - 1;
        let pairs = 1 << remaining;
        let volume = pow2_e(remaining);
        let suffix = if remaining == 0 {
            E::zero()
        } else {
            pow2_e(remaining - 1) * mask_sums[r + 1..].iter().copied().sum::<E>()
        };
        out_per_round *= inv_two;
        let shifts = |x| {
            let k = kappa(x);
            [0, 1].map(|i| {
                if r == SCATTER_RAISED_ROUNDS[i] {
                    k * head_pads[i]
                } else {
                    E::zero()
                }
            })
        };
        let nodes: [E; SCATTER_ROUND_DEGREE + 1] = std::array::from_fn(|j| {
            let x = lift(B::from(j as u64));
            let [dm, dt] = shifts(x);
            let relation = (0..pairs)
                .map(|i| {
                    let at = 2 * i;
                    affine_pair(&mask_weights, at, x)
                        * (affine_pair(&m0, at, x) + dm)
                        * (affine_pair(&tmul, at, x) + dt)
                })
                .sum::<E>();
            eps * (relation + out_per_round) + volume * (prefix + masks.round(r, x)) + suffix
        });
        if nodes[0] + nodes[1] != expected {
            return Err(format!("Nano embedding scatter: round {r} inconsistent"));
        }
        let msg: Vec<E> = std::iter::once(nodes[0])
            .chain(nodes[2..].iter().copied())
            .collect();
        absorb_ext(&mut chain, SC_ROUND, &msg);
        let point = E::challenge(&mut chain, SC_CH);
        if SCATTER_RAISED_ROUNDS.contains(&r) && kappa(point).is_zero() {
            return Err(format!(
                "Nano embedding scatter: Boolean challenge on raised round {r}"
            ));
        }
        expected = interp_nodes(&nodes, point);
        prefix += masks.round(r, point);
        rounds.push(msg);
        let [dm, dt] = shifts(point);
        fold(&mut mask_weights, remaining + 1, point, E::zero());
        fold(&mut m0, remaining + 1, point, dm);
        fold(&mut tmul, remaining + 1, point, dt);
    }
    let proof = B3ScatterProof {
        value,
        mu_t,
        rounds,
        finals: [m0[0], tmul[0]],
    };
    let claims =
        verify_scatter(context, br14_root, head_roots, tokens, head, &proof).map_err(|e| e.why)?;
    Ok((proof, claims))
}
