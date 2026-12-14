"""Prover-only adapter to the existing compiled CPU function.

This module never invokes the legacy public dataset/registration/report path.
All captures belong in PrivateOutput. It executes two actual CPU updates and
same-step endpoint-checked witness replays, not a complete training proof.
"""
from __future__ import annotations

from copy import deepcopy
import time

from .private_fixture import ProverOnlyFixture, hydrate_model
from .private_output import PrivateOutput


class PrivateRunnerError(ValueError):
    pass


class PrivateCPUTrainer:
    def __init__(self, fixture, ozaki_binary, output, *, expected_ozaki_sha256):
        self.server = None
        try:
            if type(fixture) is not ProverOnlyFixture or type(output) is not PrivateOutput:
                raise PrivateRunnerError("private runner input rejected")
            import jax
            import jax.numpy as jnp
            import numpy as np
            from .backend import OzakiServer
            from .provenance import verify_reference
            from .reference import build_model, build_step, parameter_layout
            from .trace_capture import TracePlan
            import hashlib
            import re
            from pathlib import Path
            if (type(expected_ozaki_sha256) is not str
                    or re.fullmatch(r"[0-9a-f]{64}", expected_ozaki_sha256) is None):
                raise PrivateRunnerError("private Ozaki identity rejected")
            digest = hashlib.sha256()
            with Path(ozaki_binary).open("rb") as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected_ozaki_sha256:
                raise PrivateRunnerError("private Ozaki identity rejected")
            # Disable persistent caching before any secret enters compilation.
            jax.config.update("jax_enable_compilation_cache", False)
            if (jax.default_backend() != "cpu" or jax.config.jax_enable_x64
                    or len(jax.devices()) != 1
                    or jax.config.jax_default_prng_impl != "threefry2x32"
                    or not jax.config.jax_threefry_partitionable):
                raise PrivateRunnerError("private runner CPU policy rejected")
            self.provenance = verify_reference()
            self.output = output
            self._fixture = fixture.private_payload()
            self.server = OzakiServer(ozaki_binary)
            self.model = hydrate_model(build_model(self.server), fixture)
            _, _, self.layout = parameter_layout(self.model)
            self.step_function, layout = build_step(self.model)
            if layout != self.layout:
                raise PrivateRunnerError("private runner layout rejected")
            state = self._fixture["initial_state"]

            def load(role, dtype):
                item = state[role]
                raw = np.asarray([int(x, 16) for x in item["words_hex"]], dtype=np.uint32)
                return jnp.asarray(raw.view(dtype).reshape(item["shape"]))

            self.m, self.v = load("m", np.float32), load("v", np.float32)
            self.counters, self.key = load("counters", np.int32), load("rng", np.uint32)
            self.lr = jnp.reshape(load("lr", np.float32), ())
            self.loader = deepcopy(state["loader"])
            self._next = 0
            self._compiled = None
            self.captures = []
            self.plan = TracePlan.build(self.step_function, *self._arguments(0), server=self.server)
            if self.snapshot() != state:
                raise PrivateRunnerError("private initial state rejected")
        except Exception:
            if self.server is not None:
                self.server.close()
            raise PrivateRunnerError("private runner initialization failed") from None

    def __repr__(self):
        return "<PrivateCPUTrainer prover-only>"

    def _arguments(self, index):
        from .reference import example
        return (self.model, self.m, self.v, self.counters,
                example(self._fixture["batches"][index]["tokens"]), self.key, self.lr)

    def snapshot(self):
        import jax
        import jax.numpy as jnp
        from .runner import tensor
        flat = jnp.concatenate([a.reshape(-1) for a in jax.tree_util.tree_leaves(self.model)])
        return {"masters": tensor(flat, "f32", self.layout), "m": tensor(self.m, "f32"),
                "v": tensor(self.v, "f32"), "counters": tensor(self.counters, "i32"),
                "lr": tensor(jnp.reshape(self.lr, (1,)), "f32"), "rng": tensor(self.key, "u32"),
                "loader": deepcopy(self.loader)}

    def batch(self, index):
        if type(index) is not int or not 0 <= index < 2:
            raise PrivateRunnerError("private batch rejected")
        return deepcopy(self._fixture["batches"][index])

    def _loader_after(self, next_batch):
        offsets = self._fixture["dataset"]["window_offsets"]
        return {"next_batch": next_batch,
                "token_offset": offsets[next_batch] if next_batch < 2 else offsets[1] + 8,
                "epoch": 0, "exhausted": next_batch == 2, "window_offsets": list(offsets)}

    def train_step(self, index):
        """Run one ordered update and keep every returned value private.

        The recording coordinator must obtain its independent receipt before
        asking for the next index. This low-level numerical adapter alone does
        not attest that ordering or accept a cryptographic proof.
        """
        try:
            if type(index) is not int or index != self._next or not 0 <= index < 2:
                raise PrivateRunnerError("private training order rejected")
            import equinox as eqx
            import jax
            import numpy as np
            from .runner import tensor
            incoming = self.snapshot()
            args = self._arguments(index)
            if self._compiled is None:
                self._compiled = eqx.filter_jit(self.step_function).lower(*args).compile()
            call_start = self.server.calls
            projection_start = len(self.server.projection_events)
            start = time.perf_counter()
            result = jax.block_until_ready(self._compiled(*args))
            seconds = time.perf_counter() - start
            loss, gradients, model, m, v, counters, updates, key, norm, clipped = result
            if any(np.asarray(a).dtype != np.dtype(np.float32) for a in (m, v)):
                raise PrivateRunnerError("private moment dtype rejected")
            # The replay is checked against the actual update's original
            # endpoints before a trace can be committed. It does not mutate
            # the state carried to the next update.
            replay = self.plan.capture(args, result)
            calls = self.server.calls - call_start
            if calls < 21:
                raise PrivateRunnerError("private projection inventory rejected")
            self.model, self.m, self.v, self.counters, self.key = model, m, v, counters, key
            self._next += 1
            self.loader = self._loader_after(self._next)
            outgoing = self.snapshot()
            capture = {"schema": "tiny792-prover-private-step-capture-v1", "step": index + 1,
                       "incoming": incoming, "outgoing": outgoing, "batch": self.batch(index),
                       "loss": tensor(loss, "f32"), "gradients": tensor(gradients, "f32", self.layout),
                       "updates": tensor(updates, "f32", self.layout), "norm": tensor(norm, "f32"),
                       "clipped_gradients": tensor(clipped, "f32", self.layout), "seconds": seconds,
                       "ozaki_calls_with_replay": calls,
                       "projection_components_with_replay": self.server.projection_events[projection_start:],
                       "trace": replay.to_payload()}
            self.output.write_json(f"step-{index + 1}.private.json", capture)
            self.captures.append(capture)
            return outgoing, replay
        except Exception:
            raise PrivateRunnerError("private training step failed") from None

    def close(self):
        if self.server is not None:
            self.server.close()
            self.server = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


def record_private_training(fixture_vault, output_directory, *, ozaki_binary,
                            ozaki_sha256, pcs_binary, pcs_sha256,
                            recorder_source_sha256, after_recording=None,
                            environment=None, training_policy=None,
                            training_verifier=None, training_verifier_sha256=None):
    """Register private roots, record two CPU steps, then allow bounded proofs.

    `after_recording` is trusted prover-side code. Its return value, including
    any diagnostics, is written only into the private directory. This function
    returns a fixed status and approved commitment metadata, never captures.
    It is deliberately unable to return whole-training acceptance.
    """
    import os
    import struct
    from .private_fixture import load_private_fixture
    from .private_data_words import encode_dataset_words, encode_batch_words, encode_loader_words
    from .private_registration import (NativePrivateOwner, PrivateRun, STATE_ROLES,
                                       CHANGING_ROLES, PAGE_DATA_WORDS,
                                       page_prefix, tensor_words)
    from .private_verifier import PrivateRecorderClient, replay_journal

    fixture = load_private_fixture(fixture_vault)
    payload = fixture.private_payload()

    def state_words(state):
        return {role: encode_loader_words(state[role]) if role == "loader"
                else tensor_words(state[role], role) for role in STATE_ROLES}

    def word(value):
        return struct.unpack("<I", struct.pack("<f", value))[0]

    recipe = [payload["entropy"]["training_seed_u32"],
              int(payload["initial_state"]["lr"]["words_hex"][0], 16),
              *[word(x) for x in (.9, .95, .1, 1e-8, 1.)]] + [0] * 57
    owner = recorder = None
    proof_read_fd = proof_write_fd = None
    try:
        with PrivateOutput(output_directory) as output:
            with PrivateCPUTrainer(fixture, ozaki_binary, output,
                                   expected_ozaki_sha256=ozaki_sha256) as trainer:
                if (training_verifier is None) != (training_verifier_sha256 is None):
                    raise PrivateRunnerError("private complete verifier configuration required")
                if training_verifier is not None:
                    from .private_registration import REQUIRED_TRAINING_POLICY
                    if training_policy != REQUIRED_TRAINING_POLICY:
                        raise PrivateRunnerError("private complete registration policy required")
                    proof_read_fd, proof_write_fd = os.pipe()
                owner = NativePrivateOwner(pcs_binary, expected_sha256=pcs_sha256,
                                           environment=environment,
                                           training_output_fd=proof_write_fd)
                if proof_write_fd is not None:
                    os.close(proof_write_fd)
                    proof_write_fd = None
                recorder = PrivateRecorderClient(output.prover_path() / "notary.journal",
                                                 expected_source_sha256=recorder_source_sha256,
                                                 environment=environment,
                                                 training_input_fd=proof_read_fd,
                                                 training_verifier=training_verifier,
                                                 training_verifier_sha256=training_verifier_sha256)
                if proof_read_fd is not None:
                    os.close(proof_read_fd)
                    proof_read_fd = None
                run = PrivateRun(owner, os.urandom(32).hex(), trainer.plan.layout, recorder,
                                 training_policy=training_policy)
                initial = trainer.snapshot()
                output.write_json("initial.private.json", initial)
                initial_words = state_words(initial)
                initial_words.update(recipe=recipe, dataset=encode_dataset_words(payload))
                registration = run.register(initial_words)
                messages = {}

                def retain(descriptor, role, words):
                    # This map is a private numerical-check input. Actual PCS
                    # authentication must use the live original owners instead.
                    for page in descriptor["pages"]:
                        index = page["index"]
                        chunk = words[index * PAGE_DATA_WORDS:(index + 1) * PAGE_DATA_WORDS]
                        messages[page["native"]["root"]] = (
                            page_prefix(descriptor["context"], role, index)
                            + chunk + [0] * (PAGE_DATA_WORDS - len(chunk)))

                for role, words in initial_words.items():
                    retain(registration["objects"][role], role, words)
                for index in range(2):
                    run.before_step(index + 1)
                    outgoing, trace = trainer.train_step(index)
                    outgoing_words = state_words(outgoing)
                    batch_words = encode_batch_words(trainer.batch(index))
                    record = run.commit_step(batch_words,
                                    {role: outgoing_words[role] for role in CHANGING_ROLES},
                                    list(trace.words))
                    for role in CHANGING_ROLES:
                        retain(record["outgoing_objects"][role], role, outgoing_words[role])
                    retain(record["batch"], "batch", batch_words)
                    retain(record["trace"], "trace", list(trace.words))
                run.finish_recording()
                expected = recorder.proof_expected()
                output.write_json("expected-public-history.json", expected)
                output.write_json("original-root-messages.private.json",
                                  {"schema": "tiny792-private-root-messages-v1", "roots": messages})
                # This is a bounded callback with the ORIGINAL owners. It is
                # never substituted for complete-package acceptance.
                if after_recording is not None:
                    result = after_recording(owner, recorder, run, trainer, output)
                    output.write_json("targeted-proofs.private.json", result)
                output.write_json("registration-public.json", registration)
                output.write_json("step-records-public.json", run.records)
                owner.close()
                owner = None
                recorder.close()
                recorder = None
                replayed = replay_journal(output.prover_path() / "notary.journal")
                if (replayed["registration"] != registration or replayed["records"] != run.records
                        or trainer.captures[0]["outgoing"] != trainer.captures[1]["incoming"]):
                    raise PrivateRunnerError("private recorded history rejected")
                return {"schema": "tiny792-private-recording-targeted-status-v1",
                        "scope": "two-step-recording-and-optional-bounded-proofs-only",
                        "registered_before_updates": True, "recorded_steps": 2,
                        "step_receipt_before_next_update": True,
                        "same_step_replay_endpoints_bit_equal": True,
                        "state_handoff_bit_equal": True,
                        "whole_training_verified": False,
                        "end_to_end_zero_knowledge_claim": False,
                        "original_owners_closed_after_targeted_callback": True,
                        "can_resume_this_proof_attempt": False}
    except Exception:
        raise PrivateRunnerError("private registered recording failed") from None
    finally:
        for descriptor in (proof_read_fd, proof_write_fd):
            if descriptor is not None:
                os.close(descriptor)
        if owner is not None:
            owner.close()
        if recorder is not None:
            recorder.close()
