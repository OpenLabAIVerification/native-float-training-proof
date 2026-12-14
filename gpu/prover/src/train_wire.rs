//! **Bytes for the TRAINING step proof.** `TrainStepProof` <-> `Vec<u8>`.
//!
//! `CHAINED_RUN_ARTEFACT.md` §5.1a states the sharpest thing wrong with the
//! chained-run artefact: the master roots in a step file are prover-written and
//! bound to no proof, because obligation (1) — *every step's own ARGUMENT
//! verifies* — is the one that does not cross the process boundary. Two things
//! were missing for it to cross. The first was a statement without a live
//! witness in it, which is `resident::model::train_sound::TrainLayerView`. The
//! second is this module.
//!
//! # Where the impls live, and why they are in two places
//!
//! Walking the field graph from `TrainStepProof` gives 49 named types. 21 already
//! had a `ProofWire` impl — the whole forward-chain sub-tree is exactly the
//! `ModelSoundProof` closure the inference codec was written for, so it is closed
//! and nothing new falls out of it. Of the 28 that did not, **15 are defined in
//! `zkml-reduction` and their impls are there**, next to the inference codec, so
//! that there is one wire vocabulary rather than two. The 13 below are the ones
//! defined in this crate; the orphan rule puts them here and nowhere else.
//!
//! # The injectivity argument
//!
//! A round-trip gate does not establish injectivity — round 9 broke a codec that
//! had passed an exhaustive single-bit sweep, using a multi-byte splice. What
//! establishes it is that every encoder below is a **prefix-free concatenation of
//! encoders that are themselves injective**, so the decoder's read sequence is
//! determined by the type alone and never by the data:
//!
//!  * every struct writes its fields in declaration order and reads them back in
//!    the same order. No field is optional-by-absence, no field's presence
//!    depends on another field's value, and nothing is skipped, so two distinct
//!    values differ in at least one field's bytes at a position both decoders
//!    agree on;
//!  * `Vec<T>` is `put_len` (a fixed 8-byte `u64`) followed by exactly that many
//!    `T`s. The length is fixed-width, so the boundary between the prefix and the
//!    payload is not data-dependent, and `Reader::read_len` refuses any prefix
//!    larger than the bytes remaining — which makes a forged length an `Err` and
//!    never an allocation;
//!  * `Option<T>` is a `0`/`1` tag; `Reader::opt` refuses every other byte, so a
//!    `None` and a `Some` cannot share an encoding and no third spelling exists;
//!  * every base-field element goes through `get_b`, which refuses a limb `>= p`.
//!    Without it `k` and `k + p` would be two byte strings for one field element,
//!    and this is the one place in the closure where a *shorter* argument (fixed
//!    width, so no ambiguity) would have been wrong;
//!  * the one sum type in the closure, `ChainedMultiDischarge`, gets an explicit
//!    discriminant byte and refuses any value that is not `0` or `1`.
//!
//! The packed reveal layer — minimal LEB128 varints, sign bitmaps, the sign fold
//! for field elements — is reached through the existing `CastProof` codec and is
//! not re-implemented here, so its injectivity rules apply unchanged. **Nothing
//! below invents a second packing.** That is deliberate: a new packing is a new
//! place for a non-minimal varint or a non-zero bitmap tail to be accepted, and
//! the training proof's bulk is the cast reveals, which already pack.
//!
//! # Metering fields do not cross
//!
//! `TrainStepProof::reveal_bytes`, `::master_tie_bytes`,
//! `AttnBwdAdjointProof::reveal_bytes`, `::rope_host_bytes`,
//! `MlpBwdAdjointProof::reveal_bytes` and `HeadBwdSgdProof::reveal_bytes` are
//! prover-declared counters that no verifier reads. They are NOT encoded and
//! decode to zero, exactly as `CastReduceProof::reveal_bytes` has since finding
//! #12: a field nobody reads is a field whose bytes are unbound, and 120 such
//! bytes were once the entire tamper surface of the inference proof region.
//!
//! # What this does NOT make sound
//!
//! Decoding is not verifying. A decoded `TrainStepProof` is untrusted input; the
//! verdict is still produced by
//! `resident::model::train_sound::verify_train_step_sound_with_policy`, unchanged.

use zkml_reduction::proof_wire::{
    get_e, get_es, get_opt_pw, get_vec_pw, put_e, put_es, put_opt_pw, put_vec_pw, ProofWire,
    WireDyadic,
};
use zkml_verifier::wire::{self, Reader, WireError};

use crate::cast::{CastProof, ChainedMultiDischarge};
use crate::dyadic::Dyadic;
use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroProofExt};
use crate::logup::{CastViaLogupProof, CommittedLookupProof, FixedCastLookupProof};
use crate::resident::attn::backward_sound::{
    AttnBwdAdjointProof, AttnBwdGroupProof, AttnBwdHeadProof,
};
use crate::resident::head::backward_sound::HeadBwdSgdProof;
use crate::resident::mlp::sound::MlpBwdAdjointProof;
use crate::resident::model::train_sound::{LayerTrainProof, MasterTie, TrainStepProof};
use crate::stark::model::backward_ext::ModelEmbedScatterProofExt;

type B = Goldilocks;


// ---------------------------------------------------------------------------
// the committed-LogUp cast discharge
// ---------------------------------------------------------------------------

impl ProofWire for CommittedLookupProof {
    fn put(&self, w: &mut Vec<u8>) {
        // The multiplicities are counts, not field elements: the argument reads
        // them as integers, so every `u64` is a legal value and there is no
        // canonical-limb rule to apply.
        wire::put_len(w, self.multiplicities.len());
        for m in &self.multiplicities {
            wire::put_u64(w, *m);
        }
        self.w_comm.put(w);
        self.h0_comm.put(w);
        self.h1_comm.put(w);
        self.sc_a.put(w);
        self.sc_b.put(w);
        put_e(w, self.h0_a);
        put_e(w, self.h1_a);
        self.h0_a_proof.put(w);
        self.h1_a_proof.put(w);
        put_e(w, self.h0_b);
        put_e(w, self.h1_b);
        put_e(w, self.w_b);
        self.h0_b_proof.put(w);
        self.h1_b_proof.put(w);
        self.w_b_proof.put(w);
        #[cfg(feature = "field_k3")]
        {
            self.h2.comm.put(w);
            put_e(w, self.h2.a);
            self.h2.a_proof.put(w);
            put_e(w, self.h2.b);
            self.h2.b_proof.put(w);
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(CommittedLookupProof {
            multiplicities: r.vec(|r| r.u64())?,
            w_comm: LigeroCommitment::get(r)?,
            h0_comm: LigeroCommitment::get(r)?,
            h1_comm: LigeroCommitment::get(r)?,
            sc_a: ProofWire::get(r)?,
            sc_b: ProofWire::get(r)?,
            h0_a: get_e(r)?,
            h1_a: get_e(r)?,
            h0_a_proof: LigeroProofExt::get(r)?,
            h1_a_proof: LigeroProofExt::get(r)?,
            h0_b: get_e(r)?,
            h1_b: get_e(r)?,
            w_b: get_e(r)?,
            h0_b_proof: LigeroProofExt::get(r)?,
            h1_b_proof: LigeroProofExt::get(r)?,
            w_b_proof: LigeroProofExt::get(r)?,
            #[cfg(feature = "field_k3")]
            h2: zkml_reduction::committed_cast_logup::HelperCol2 {
                comm: LigeroCommitment::get(r)?,
                a: get_e(r)?,
                a_proof: LigeroProofExt::get(r)?,
                b: get_e(r)?,
                b_proof: LigeroProofExt::get(r)?,
            },
        })
    }
}

impl ProofWire for FixedCastLookupProof {
    fn put(&self, w: &mut Vec<u8>) {
        self.w_comm.put(w);
        self.r_lookup.put(w);
        self.o_lookup.put(w);
        put_e(w, self.w_lin);
        put_e(w, self.o_lin);
        put_e(w, self.r_lin);
        self.w_lin_proof.put(w);
        self.o_lin_proof.put(w);
        self.r_lin_proof.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(FixedCastLookupProof {
            w_comm: LigeroCommitment::get(r)?,
            r_lookup: CommittedLookupProof::get(r)?,
            o_lookup: CommittedLookupProof::get(r)?,
            w_lin: get_e(r)?,
            o_lin: get_e(r)?,
            r_lin: get_e(r)?,
            w_lin_proof: LigeroProofExt::get(r)?,
            o_lin_proof: LigeroProofExt::get(r)?,
            r_lin_proof: LigeroProofExt::get(r)?,
        })
    }
}

impl ProofWire for CastViaLogupProof {
    fn put(&self, w: &mut Vec<u8>) {
        self.fixed.put(w);
        put_es(w, &self.o_at);
        put_vec_pw(w, &self.o_at_proof);
        put_e(w, self.w_at);
        self.w_at_proof.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(CastViaLogupProof {
            fixed: FixedCastLookupProof::get(r)?,
            o_at: get_es(r)?,
            o_at_proof: get_vec_pw(r)?,
            w_at: get_e(r)?,
            w_at_proof: LigeroProofExt::get(r)?,
        })
    }
}

/// **THE ONLY SUM TYPE IN THE CLOSURE**, so the only place a discriminant byte
/// is written. `0` is the reveal discharge and `1` the committed-LogUp one; any
/// other byte is `BadTag`, which is what stops a third spelling existing.
impl<T: WireDyadic + Dyadic> ProofWire for ChainedMultiDischarge<T> {
    fn put(&self, w: &mut Vec<u8>) {
        match self {
            ChainedMultiDischarge::Reveal(p) => {
                wire::put_u8(w, 0);
                p.put(w);
            }
            ChainedMultiDischarge::LogupFixed { proof, out_k, ob } => {
                wire::put_u8(w, 1);
                proof.put(w);
                wire::put_i64(w, *out_k as i64);
                wire::put_u32(w, *ob);
            }
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        match r.u8()? {
            0 => Ok(ChainedMultiDischarge::Reveal(CastProof::<B, T>::get(r)?)),
            1 => {
                let proof = CastViaLogupProof::get(r)?;
                let out_k64 = r.i64()?;
                let out_k = i32::try_from(out_k64).map_err(|_| WireError::NonCanonical)?;
                Ok(ChainedMultiDischarge::LogupFixed { proof, out_k, ob: r.u32()? })
            }
            _ => Err(WireError::BadTag),
        }
    }
}

// ---------------------------------------------------------------------------
// the per-master tie
// ---------------------------------------------------------------------------

impl ProofWire for MasterTie {
    fn put(&self, w: &mut Vec<u8>) {
        self.cast.put(w);
        put_vec_pw(w, &self.opens);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(MasterTie { cast: ProofWire::get(r)?, opens: get_vec_pw(r)? })
    }
}

// ---------------------------------------------------------------------------
// the embedding scatter and the head
// ---------------------------------------------------------------------------

impl ProofWire for ModelEmbedScatterProofExt {
    fn put(&self, w: &mut Vec<u8>) {
        self.sgd.put(w);
        self.bwd.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(ModelEmbedScatterProofExt { sgd: ProofWire::get(r)?, bwd: ProofWire::get(r)? })
    }
}

impl ProofWire for HeadBwdSgdProof {
    fn put(&self, w: &mut Vec<u8>) {
        self.drms.put(w);
        self.mm_bwd.put(w);
        self.sgd.put(w);
        self.bwd_wg.put(w);
        self.glp_batch.put(w);
        self.ce.put(w);
        self.mm_fwd.put(w);
        self.nf_batch.put(w);
        self.fwd_norm.put(w);
        self.x_batch.put(w);
        put_opt_pw(w, &self.cast);
        // `reveal_bytes`: metering, not encoded. See the module docs.
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(HeadBwdSgdProof {
            drms: ProofWire::get(r)?,
            mm_bwd: ProofWire::get(r)?,
            sgd: ProofWire::get(r)?,
            bwd_wg: ProofWire::get(r)?,
            glp_batch: ProofWire::get(r)?,
            ce: ProofWire::get(r)?,
            mm_fwd: ProofWire::get(r)?,
            nf_batch: ProofWire::get(r)?,
            fwd_norm: ProofWire::get(r)?,
            x_batch: ProofWire::get(r)?,
            cast: get_opt_pw::<CastProof<B, crate::fp8::Fp8>>(r)?,
            reveal_bytes: 0,
        })
    }
}

// ---------------------------------------------------------------------------
// the attention backward
// ---------------------------------------------------------------------------

impl ProofWire for AttnBwdHeadProof {
    fn put(&self, w: &mut Vec<u8>) {
        self.bt_wq.put(w);
        self.wg_wo.put(w);
        self.wg_wq.put(w);
        self.gqp_batch.put(w);
        self.q_rope_bwd.put(w);
        self.qk_mm.put(w);
        self.kd_outer.put(w);
        self.gs_batch.put(w);
        self.dsoftmax.put(w);
        self.bt_v.put(w);
        self.vd_outer.put(w);
        self.gav_batch.put(w);
        self.bt_wo.put(w);
        self.av_mm.put(w);
        self.p_batch.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(AttnBwdHeadProof {
            bt_wq: ProofWire::get(r)?,
            wg_wo: ProofWire::get(r)?,
            wg_wq: ProofWire::get(r)?,
            gqp_batch: ProofWire::get(r)?,
            q_rope_bwd: ProofWire::get(r)?,
            qk_mm: ProofWire::get(r)?,
            kd_outer: ProofWire::get(r)?,
            gs_batch: ProofWire::get(r)?,
            dsoftmax: ProofWire::get(r)?,
            bt_v: ProofWire::get(r)?,
            vd_outer: ProofWire::get(r)?,
            gav_batch: ProofWire::get(r)?,
            bt_wo: ProofWire::get(r)?,
            av_mm: ProofWire::get(r)?,
            p_batch: ProofWire::get(r)?,
        })
    }
}

impl ProofWire for AttnBwdGroupProof {
    fn put(&self, w: &mut Vec<u8>) {
        self.bt_wk.put(w);
        self.bt_wv.put(w);
        self.wg_wk.put(w);
        self.wg_wv.put(w);
        self.gkp_batch.put(w);
        self.gv_batch.put(w);
        self.k_rope_bwd.put(w);
        put_es(w, &self.kd_ats);
        put_es(w, &self.vd_ats);
        put_opt_pw(w, &self.k_batch);
        put_opt_pw(w, &self.v_batch);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(AttnBwdGroupProof {
            bt_wk: ProofWire::get(r)?,
            bt_wv: ProofWire::get(r)?,
            wg_wk: ProofWire::get(r)?,
            wg_wv: ProofWire::get(r)?,
            gkp_batch: ProofWire::get(r)?,
            gv_batch: ProofWire::get(r)?,
            k_rope_bwd: ProofWire::get(r)?,
            kd_ats: get_es(r)?,
            vd_ats: get_es(r)?,
            k_batch: get_opt_pw(r)?,
            v_batch: get_opt_pw(r)?,
        })
    }
}

impl ProofWire for AttnBwdAdjointProof {
    fn put(&self, w: &mut Vec<u8>) {
        self.drms.put(w);
        put_es(w, &self.leg_ats);
        put_vec_pw(w, &self.heads);
        put_vec_pw(w, &self.groups);
        self.n1_batch.put(w);
        self.grad_attn_batch.put(w);
        // `reveal_bytes` / `rope_host_bytes`: metering, not encoded.
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(AttnBwdAdjointProof {
            drms: ProofWire::get(r)?,
            leg_ats: get_es(r)?,
            heads: get_vec_pw(r)?,
            groups: get_vec_pw(r)?,
            n1_batch: ProofWire::get(r)?,
            grad_attn_batch: ProofWire::get(r)?,
            reveal_bytes: 0,
            rope_host_bytes: 0,
        })
    }
}

// ---------------------------------------------------------------------------
// the MLP backward
// ---------------------------------------------------------------------------

impl ProofWire for MlpBwdAdjointProof {
    fn put(&self, w: &mut Vec<u8>) {
        self.drms.put(w);
        put_e(w, self.gng_at);
        self.bt_gate.put(w);
        self.bt_up.put(w);
        self.wg_down.put(w);
        self.wg_gate.put(w);
        self.wg_up.put(w);
        self.gate_batch.put(w);
        self.up_batch.put(w);
        self.dsilu.put(w);
        self.dmul.put(w);
        self.bt_down.put(w);
        self.grad_out_batch.put(w);
        self.normed_batch.put(w);
        // `reveal_bytes`: metering, not encoded.
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(MlpBwdAdjointProof {
            drms: ProofWire::get(r)?,
            gng_at: get_e(r)?,
            bt_gate: ProofWire::get(r)?,
            bt_up: ProofWire::get(r)?,
            wg_down: ProofWire::get(r)?,
            wg_gate: ProofWire::get(r)?,
            wg_up: ProofWire::get(r)?,
            gate_batch: ProofWire::get(r)?,
            up_batch: ProofWire::get(r)?,
            dsilu: ProofWire::get(r)?,
            dmul: ProofWire::get(r)?,
            bt_down: ProofWire::get(r)?,
            grad_out_batch: ProofWire::get(r)?,
            normed_batch: ProofWire::get(r)?,
            reveal_bytes: 0,
        })
    }
}

// ---------------------------------------------------------------------------
// the step
// ---------------------------------------------------------------------------

impl ProofWire for LayerTrainProof {
    fn put(&self, w: &mut Vec<u8>) {
        put_e(w, self.attn_split_at);
        put_vec_pw(w, &self.sgd_wo);
        put_vec_pw(w, &self.sgd_wq);
        put_vec_pw(w, &self.sgd_wk);
        put_vec_pw(w, &self.sgd_wv);
        self.attn.put(w);
        put_vec_pw(w, &self.p_close);
        put_vec_pw(w, &self.q_join);
        put_vec_pw(w, &self.k_join);
        self.x2_batch.put(w);
        put_e(w, self.mlp_split_at);
        self.sgd_down.put(w);
        self.sgd_gate.put(w);
        self.sgd_up.put(w);
        self.mlp.put(w);
        self.x3_batch.put(w);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(LayerTrainProof {
            attn_split_at: get_e(r)?,
            sgd_wo: get_vec_pw(r)?,
            sgd_wq: get_vec_pw(r)?,
            sgd_wk: get_vec_pw(r)?,
            sgd_wv: get_vec_pw(r)?,
            attn: ProofWire::get(r)?,
            p_close: get_vec_pw(r)?,
            q_join: get_vec_pw(r)?,
            k_join: get_vec_pw(r)?,
            x2_batch: ProofWire::get(r)?,
            mlp_split_at: get_e(r)?,
            sgd_down: ProofWire::get(r)?,
            sgd_gate: ProofWire::get(r)?,
            sgd_up: ProofWire::get(r)?,
            mlp: ProofWire::get(r)?,
            x3_batch: ProofWire::get(r)?,
        })
    }
}

impl ProofWire for TrainStepProof {
    fn put(&self, w: &mut Vec<u8>) {
        put_es(w, &self.wprime_ats);
        put_e(w, self.eprime_at);
        self.embed.put(w);
        put_vec_pw(w, &self.layers);
        self.head.put(w);
        // The forward chain, its landing opening and the gather are `Option`s
        // governed by ONE public policy (`Joins`), and the verifier refuses a
        // presence pattern that does not match it. They are still encoded as
        // three independent tags: making one imply another would let a decoder
        // synthesise a field the encoder did not write, which is the shape of
        // "a value reaching the verifier without reaching the transcript".
        wire::put_opt(w, &self.forward, |w, v| put_vec_pw(w, v));
        put_opt_pw(w, &self.x0_open);
        put_opt_pw(w, &self.gather);
        self.head_tie.put(w);
        wire::put_len(w, self.ties.len());
        for l in &self.ties {
            put_vec_pw(w, l);
        }
        put_vec_pw(w, &self.emb_opens);
        self.x_final_open.put(w);
        put_vec_pw(w, &self.next_opens);
        // `reveal_bytes` / `master_tie_bytes`: metering, not encoded.
    }
    fn get(r: &mut Reader<'_>) -> Result<Self, WireError> {
        Ok(TrainStepProof {
            wprime_ats: get_es(r)?,
            eprime_at: get_e(r)?,
            embed: ProofWire::get(r)?,
            layers: get_vec_pw(r)?,
            head: ProofWire::get(r)?,
            forward: r.opt(get_vec_pw)?,
            x0_open: get_opt_pw(r)?,
            gather: get_opt_pw(r)?,
            head_tie: ProofWire::get(r)?,
            ties: r.vec(get_vec_pw)?,
            emb_opens: get_vec_pw(r)?,
            x_final_open: ProofWire::get(r)?,
            next_opens: get_vec_pw(r)?,
            reveal_bytes: 0,
            master_tie_bytes: 0,
        })
    }
}

/// Serialize a whole training step proof.
pub fn train_proof_to_bytes(p: &TrainStepProof) -> Vec<u8> {
    let mut w = Vec::new();
    p.put(&mut w);
    w
}

/// Parse bytes produced by [`train_proof_to_bytes`]. Total: never panics.
pub fn train_proof_from_bytes(buf: &[u8]) -> Result<TrainStepProof, WireError> {
    let mut r = Reader::new(buf);
    let p = TrainStepProof::get(&mut r)?;
    // TRAILING BYTES ARE A REFUSAL. A proof with a payload stapled to the end is
    // not the proof it decodes to, and without this a file could carry arbitrary
    // unbound bytes past the last field.
    r.finish()?;
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resident::model::train_sound::{self as tr, tests as fx};

    /// A real proof, from the fixture every training tamper gate forges against.
    ///
    /// The SiLU spec is the fixture's OWN (`tamper_fixture` derives it from a
    /// forward-only pass), not the public fp8 derivation: the fixture's table is
    /// a synthetic one, and holding its proof to a different spec would make the
    /// gate fail for a reason that has nothing to do with the codec.
    fn a_real_run() -> (fx::Fx, fx::Run, Box<dyn Fn(B) -> B>) {
        let (f, spec) = fx::tamper_fixture();
        let r = fx::run(&f);
        (f, r, Box::new(spec))
    }

    /// **THE POINT OF THE WHOLE MODULE**: a training step proof survives a trip
    /// through bytes and the SAME verifier still accepts it.
    ///
    /// The pairing matters. A round trip that only compares structs would pass
    /// for a codec that drops a field both sides ignore; a verification that only
    /// ran on the original would pass for a codec that never ran. This encodes,
    /// decodes, and verifies the DECODED object.
    #[test]
    fn a_training_step_proof_round_trips_through_bytes_and_still_verifies() {
        let (f, r, spec) = a_real_run();
        let spec: &dyn Fn(B) -> B = &*spec;
        let bytes = train_proof_to_bytes(&r.proof);
        assert!(!bytes.is_empty());
        eprintln!("[train wire] the fixture step proof is {} bytes", bytes.len());
        let back = train_proof_from_bytes(&bytes).expect("an honest proof must decode");
        // CANONICAL: the decoded object re-encodes to the identical byte string.
        assert_eq!(train_proof_to_bytes(&back), bytes, "the codec is not canonical");

        let pubp = fx::public(&r, &f, spec, None);
        // THE CONTROL. Without it "the decoded proof verifies" is consistent
        // with a harness that accepts anything, and with a harness that accepts
        // nothing the gate would fail for a reason that is not the codec's.
        assert!(
            fx::verifies_proof(&r, &pubp, &r.proof),
            "the ORIGINAL proof must verify — otherwise this gate says nothing about bytes"
        );
        assert!(
            fx::verifies_proof(&r, &pubp, &back),
            "the DECODED proof must verify against the same statement"
        );
    }

    /// **INJECTIVITY, EXHAUSTIVELY OVER SINGLE-BIT MUTATIONS.**
    ///
    /// The property asserted is not "a flipped bit rejects" — a codec can be
    /// perfectly malleable and still reject most flips. It is the stronger one:
    ///
    /// > for every mutated buffer `m`, if `decode(m)` succeeds then
    /// > `encode(decode(m)) == m`.
    ///
    /// That says no two byte strings decode to the same proof, which is what
    /// "injective" means and what a round-trip gate does NOT establish. A codec
    /// that accepted a non-minimal varint, a non-zero bitmap tail or both
    /// spellings of a sign-folded element fails HERE (the second spelling
    /// decodes, and re-encodes to the first), while passing a round trip.
    ///
    /// Also asserts totality: no mutation may panic.
    #[test]
    fn no_two_byte_strings_decode_to_the_same_training_step_proof() {
        let (_f, r, _spec) = a_real_run();
        let bytes = train_proof_to_bytes(&r.proof);
        let mut accepted = 0usize;
        // STRIDED, and the stride is stated rather than hidden. A full sweep is
        // 8 × 84 kB = 671k decode-and-re-encode round trips of an 84 kB proof,
        // which is minutes in the debug profile; `MUTATION_STRIDE` is coprime to
        // every field width in the format, so the sampled positions walk through
        // every region of the proof rather than landing on one alignment.
        //
        // Exhaustiveness is NOT what makes this evidence — a sweep can only ever
        // sample. The argument is the structural one in the module docs, and this
        // is the check on it.
        const MUTATION_STRIDE: usize = 397;
        for i in (0..bytes.len()).step_by(MUTATION_STRIDE) {
            for bit in 0..8 {
                let mut m = bytes.clone();
                m[i] ^= 1 << bit;
                if let Ok(p) = train_proof_from_bytes(&m) {
                    accepted += 1;
                    assert_eq!(
                        train_proof_to_bytes(&p),
                        m,
                        "byte {i} bit {bit}: two byte strings decode to one proof"
                    );
                }
            }
        }
        // A control: if NOTHING were accepted the assertion above would be
        // vacuous. Honest proofs contain plenty of freely-mutable payload (field
        // element low bits, revealed magnitudes), so this must be non-zero.
        assert!(accepted > 0, "no mutation decoded — the injectivity check was vacuous");
    }

    /// **THE MULTI-BYTE SPLICE.** Round 9 broke a codec that had passed an
    /// exhaustive single-bit sweep, using exactly this: a splice moves a whole
    /// well-formed record, which a bit flip cannot do, so the two families are
    /// not substitutes for each other.
    ///
    /// Three shapes, over a stride of offsets: a chunk duplicated over its
    /// neighbour, two chunks swapped, and a chunk deleted (which also exercises
    /// every length prefix downstream of it).
    #[test]
    fn a_multi_byte_splice_cannot_produce_a_second_spelling() {
        let (_f, r, _spec) = a_real_run();
        let bytes = train_proof_to_bytes(&r.proof);
        let n = bytes.len();
        let check = |m: Vec<u8>, what: &str| {
            if let Ok(p) = train_proof_from_bytes(&m) {
                assert_eq!(train_proof_to_bytes(&p), m, "{what}: a second spelling exists");
            }
        };
        for w in [1usize, 3, 8, 16, 32] {
            let mut i = 0usize;
            while i + 2 * w <= n {
                // duplicate: [i, i+w) copied over [i+w, i+2w)
                let mut m = bytes.clone();
                let (lo, hi) = m.split_at_mut(i + w);
                hi[..w].copy_from_slice(&lo[i..i + w]);
                check(m, "duplicate");
                // swap two chunks
                let mut m = bytes.clone();
                for k in 0..w {
                    m.swap(i + k, i + w + k);
                }
                check(m, "swap");
                // delete a chunk
                let mut m = bytes.clone();
                m.drain(i..i + w);
                check(m, "delete");
                i += 1999;
            }
        }
    }

    /// The three refusals a length-prefixed format lives or dies by, asserted on
    /// the VARIANT and not merely on "an error": a decoder that starts returning
    /// `Truncated` where it returned `NonCanonical` has changed meaning.
    #[test]
    fn the_training_codec_refuses_truncation_trailing_bytes_and_forged_lengths() {
        use rayon::prelude::*;
        let (_f, r, _spec) = a_real_run();
        let bytes = train_proof_to_bytes(&r.proof);

        // Every truncation, on a stride, is a refusal and never a panic.
        let cuts: Vec<usize> = (0..bytes.len()).step_by(7).collect();
        let checked: usize = cuts
            .par_iter()
            .map(|&cut| {
                assert!(
                    train_proof_from_bytes(&bytes[..cut]).is_err(),
                    "a truncation at {cut} decoded"
                );
                1usize
            })
            .sum();
        assert_eq!(checked, cuts.len(), "every strided truncation cut must be checked");
        // A byte stapled to the end is not the proof it decodes to.
        let mut extra = bytes.clone();
        extra.push(0);
        assert_eq!(train_proof_from_bytes(&extra).err(), Some(WireError::TrailingBytes));

        // THE OOM GUARD. The first field is `wprime_ats`, whose 8-byte `u64`
        // length prefix leads the buffer. Forge it to `u64::MAX` and the decoder
        // must refuse on the prefix rather than try to reserve 2^64 elements.
        let mut huge = bytes.clone();
        huge[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(train_proof_from_bytes(&huge).err(), Some(WireError::BadLength));
    }

    /// A field element limb `>= p` is refused. Without this rule `k` and `k + p`
    /// are two byte strings for one element and every claim above is vacuous —
    /// so it is asserted directly rather than left to the sweep to find.
    #[test]
    fn a_non_canonical_field_limb_is_refused_by_the_training_codec() {
        let (_f, r, _spec) = a_real_run();
        let bytes = train_proof_to_bytes(&r.proof);
        // `wprime_ats[0].c0` sits at offset 8, right after the length prefix.
        let mut bad = bytes.clone();
        bad[8..16].copy_from_slice(&zkml_reduction::proof_wire::GOLDILOCKS_MODULUS.to_le_bytes());
        assert_eq!(train_proof_from_bytes(&bad).err(), Some(WireError::NonCanonical));
    }
}
