//! Independent expected-statement verifier for the complete bounded private
//! CPU training relation. Conditional native PCS/ZK assumptions still apply.
//! Eight matrix tensors, optionally three trainable normalization gains.
//! No stock GPU equivalence or optimizer proof is inferred.
use super::{
    argument, arithmetic, attention_circuit as attention, head_probability_circuit as probability,
    loss_circuit as loss, mlp_circuit as mlp, norm_circuit as norm, step_circuit as circuit,
    token_binding_circuit::LabelRule,
};
use crate::adamw_native_private_pcs::{self as pcs, Root};
use crate::hash_pcs::LigeroCommitment;
use crate::rope::RopeConfig;
use crate::stark::norm::RmsNormParams;
use crate::wide_exp::WideExpConfig;
use zkml_verifier::wire::{self, Reader, WireError};
pub const MAX_CONTEXT: usize = 128;
pub const MAX_STATEMENT_BYTES: usize = 4096;
pub const MAX_PROOF_BYTES: usize = argument::MAX_PROOF_BYTES + 32;
#[derive(Clone)]
pub struct Statement {
    pub profile: circuit::Profile,
    pub context: Vec<u8>,
    /// Ordered tokens, all parameter weights, their gradients, scalar loss.
    pub roots: Vec<Root>,
}
pub type Proof = argument::Proof;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Profile,
    Context,
    Root,
    Circuit,
    Layout,
    Arithmetic,
    Join,
}
impl Statement {
    pub fn validate(&self) -> Result<(), Error> {
        self.profile.validate().map_err(|_| Error::Profile)?;
        if !self.profile.mlp.private_h_scales {
            return Err(Error::Profile);
        }
        if self.context.len() > MAX_CONTEXT {
            return Err(Error::Context);
        }
        if self.roots.len() != 2 * circuit::weight_names(&self.profile).len() + 2 {
            return Err(Error::Root);
        }
        for r in &self.roots {
            pcs::geometry(r).map_err(|_| Error::Root)?;
            if r.variables != pcs::MIN_VARIABLES {
                return Err(Error::Root);
            }
        }
        Ok(())
    }
}
pub fn context(st: &Statement) -> Result<Vec<u8>, Error> {
    st.validate()?;
    let mut out = b"PRIVATE-CPU-TRAINING-SSA-GKR-S4-D4-F2-V4-v2\0".to_vec();
    out.extend(statement_to_bytes(st));
    Ok(out)
}
pub fn approved(
    st: &Statement,
) -> Result<(arithmetic::Circuit, Vec<(String, Vec<arithmetic::Wire>)>), Error> {
    st.validate()?;
    let t = circuit::Trace::dummy(&st.profile).map_err(|_| Error::Circuit)?;
    let compiled = circuit::compile(&st.profile, &t).map_err(|_| Error::Circuit)?;
    Ok((compiled.circuit, compiled.groups))
}
pub fn verify(st: &Statement, p: &Proof) -> Result<(), Error> {
    let context = context(st)?;
    let (c, groups) = approved(st)?;
    argument::verify(&c.program, &groups, &st.roots, &context, p).map_err(|_| Error::Arithmetic)
}
fn put_root(out: &mut Vec<u8>, r: &Root) {
    wire::put_usize(out, r.variables);
    wire::put_bool(out, r.commitment.hide);
    wire::put_arr32(out, &r.commitment.root)
}
fn get_root(r: &mut Reader<'_>) -> Result<Root, WireError> {
    let variables = r.usize()?;
    let hide = r.bool()?;
    Ok(Root {
        variables,
        commitment: LigeroCommitment::with_hiding(r.arr32()?, hide),
    })
}
fn small(r: &mut Reader<'_>) -> Result<u32, WireError> {
    u32::try_from(r.usize()?).map_err(|_| WireError::BadLength)
}
fn bytes<'a>(r: &mut Reader<'a>, max: usize) -> Result<&'a [u8], WireError> {
    let n = r.read_len()?;
    if n > max {
        return Err(WireError::BadLength);
    }
    r.take(n)
}
pub fn statement_to_bytes(st: &Statement) -> Vec<u8> {
    let mut out = if st.profile.norms[0].trainable_gains {
        b"PSTEPS04".to_vec()
    } else {
        b"PSTEPS03".to_vec()
    };
    let p = &st.profile;
    let a = &p.attention;
    for n in [
        a.n1_frac,
        a.rope_out_frac,
        a.v_pre_frac,
        a.requant_frac,
        a.attn_frac,
    ] {
        wire::put_usize(&mut out, n as usize)
    }
    wire::put_bool(&mut out, a.head_domain);
    let m = &p.mlp;
    for n in [m.gate_frac, m.h_frac, m.x2_frac, m.out_frac, m.x3_frac] {
        wire::put_usize(&mut out, n as usize)
    }
    // Adaptive h scales deliberately have NO fields in the public profile.
    for n in &p.norms {
        let r = &n.params;
        wire::put_usize(&mut out, r.n_col);
        wire::put_usize(&mut out, r.in_frac as usize);
        wire::put_usize(&mut out, r.r_frac as usize);
        out.extend(r.eps_magnitude.to_le_bytes());
        wire::put_usize(&mut out, r.accuracy_bits as usize)
    }
    for n in [
        p.probability.config.digit_bits,
        p.probability.config.num_digits,
        p.probability.config.frac_bits,
        p.probability.config.out_frac_bits,
    ] {
        wire::put_usize(&mut out, n as usize)
    }
    out.push(match p.loss.label_rule {
        LabelRule::RowAligned => 0,
        LabelRule::ShiftedNextToken => 1,
    });
    wire::put_bytes(&mut out, &st.context);
    for r in &st.roots {
        put_root(&mut out, r)
    }
    out
}
pub fn statement_from_bytes(data: &[u8]) -> Result<Statement, WireError> {
    if data.len() > MAX_STATEMENT_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(data);
    let gains = match r.take(8)? {
        b"PSTEPS03" => false,
        b"PSTEPS04" => true,
        _ => return Err(WireError::BadFraming),
    };
    let a = attention::Profile {
        sequence: 4,
        features: 4,
        n1_frac: small(&mut r)?,
        rope_out_frac: small(&mut r)?,
        v_pre_frac: small(&mut r)?,
        requant_frac: small(&mut r)?,
        attn_frac: small(&mut r)?,
        head_domain: r.bool()?,
        rope: RopeConfig::llama(2, 2, 0),
    };
    let m = mlp::Profile {
        sequence: 4,
        width: 4,
        ff: 2,
        private_h_scales: true,
        gate_frac: small(&mut r)?,
        h_frac: small(&mut r)?,
        h_operand_frac: 0,
        h_block: 8,
        h_block_fracs: vec![],
        x2_frac: small(&mut r)?,
        out_frac: small(&mut r)?,
        out_shift: 0,
        x3_frac: small(&mut r)?,
    };
    let mut ns = Vec::new();
    for _ in 0..3 {
        ns.push(norm::Profile {
            rows: 4,
            trainable_gains: gains,
            params: RmsNormParams {
                n_col: r.usize()?,
                in_frac: small(&mut r)?,
                r_frac: small(&mut r)?,
                eps_magnitude: u64::from_le_bytes(r.take(8)?.try_into().unwrap()),
                accuracy_bits: small(&mut r)?,
            },
        })
    }
    let probability = probability::Profile {
        sequence: 4,
        logical_vocab: 4,
        storage_vocab: 4,
        config: WideExpConfig {
            digit_bits: small(&mut r)?,
            num_digits: small(&mut r)?,
            frac_bits: small(&mut r)?,
            out_frac_bits: small(&mut r)?,
        },
    };
    let label_rule = match r.u8()? {
        0 => LabelRule::RowAligned,
        1 => LabelRule::ShiftedNextToken,
        _ => return Err(WireError::BadTag),
    };
    let context = bytes(&mut r, MAX_CONTEXT)?.to_vec();
    let roots = (0..if gains { 24 } else { 18 })
        .map(|_| get_root(&mut r))
        .collect::<Result<Vec<_>, _>>()?;
    r.finish()?;
    let st = Statement {
        profile: circuit::Profile {
            attention: a,
            mlp: m,
            norms: ns.try_into().map_err(|_| WireError::BadLength)?,
            probability,
            loss: loss::Profile {
                sequence: 4,
                vocab: 4,
                label_rule,
            },
        },
        context,
        roots,
    };
    st.validate().map_err(|_| WireError::NonCanonical)?;
    Ok(st)
}
pub fn proof_to_bytes(p: &Proof) -> Vec<u8> {
    let mut out = b"PSTEPP02".to_vec();
    wire::put_bytes(&mut out, &argument::proof_to_bytes(p));
    out
}
pub fn proof_from_bytes(data: &[u8]) -> Result<Proof, WireError> {
    if data.len() > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(data);
    if r.take(8)? != b"PSTEPP02" {
        return Err(WireError::BadFraming);
    }
    let proof = argument::proof_from_bytes(bytes(&mut r, argument::MAX_PROOF_BYTES)?)?;
    r.finish()?;
    Ok(proof)
}
