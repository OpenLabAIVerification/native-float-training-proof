"""Genuine private PCS -> recorder process -> two records -> durable replay.

Opt in with DEEPSEEK_PRIVATE_PCS_BINARY and DEEPSEEK_PRIVATE_PCS_SHA256.
Run in the admitted compiled CPU reference environment. The layout is derived
from current source, without executing a training step. Payloads are synthetic
storage canaries, not a numerically valid training witness or proof evidence.
No commitment, layout validator, recorder or process is mocked.
"""
from copy import deepcopy
import os
from pathlib import Path
import stat
import tempfile
import unittest

from . import private_registration as p
from .private_verifier import (
    PrivateRecorderClient, replay_journal, source_fingerprints,
)


def current_layout():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from . import reference
    from .provenance import verify_reference
    from .trace_capture import TracePlan

    verify_reference()
    if jax.default_backend() != 'cpu' or jax.config.jax_enable_x64:
        raise RuntimeError('this integration requires the pinned CPU profile')
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('data',),
                            axis_types=(jax.sharding.AxisType.Explicit,))
    with jax.set_mesh(mesh):
        server = object()  # Structural tracing only; no Ozaki process or step.
        model = reference.build_model(server)
        step, _ = reference.build_step(model)
        arguments = (model, jnp.zeros(792, dtype=jnp.float32),
            jnp.zeros(792, dtype=jnp.float32), jnp.zeros(3, dtype=jnp.int32),
            reference.example([0, 1, 2, 3, 4, 5, 6, 7]),
            jax.random.PRNGKey(1), jnp.asarray(.0006, dtype=jnp.float32))
        plan = TracePlan.build(step, *arguments, server=server)
    if len(plan.layout['entries']) != 1949 or plan.word_count != p.TRACE_WORDS:
        raise RuntimeError('current private trace geometry changed')
    # PrivateRun also validates the complete current layout and pinned digest.
    return plan.layout


def initial_words():
    words = {role: [0] * p.ROLE_WORDS[role] for role in p.INITIAL_ROLES}
    for role, value in (('recipe', 0x13579bdf), ('dataset', 0x2468ace0),
                        ('masters', 0x3f123456), ('m', 0x3dcccccd),
                        ('v', 0x3c23d70b), ('lr', 0x3a1d4952),
                        ('rng', 0x12345678)):
        words[role][0] = value
    return words


def descriptors(registration, records):
    result = list(registration['objects'].values())
    for record in records:
        result.extend(record['outgoing_objects'].values())
        result.extend((record['batch'], record['trace']))
    return result


class GenuinePrivateCommitmentJournalTests(unittest.TestCase):
    def assert_status(self, owner, count, *, frozen=False):
        status = owner.opening_status()
        self.assertEqual(status, {
            'retained_allocations': count,
            'opening_counts': [0] * count,
            # The Rust field denotes recording readiness after freeze, not
            # proof generation. This test never invokes a prove operation.
            'proof_phase_started': frozen,
        })

    def test_genuine_pages_register_two_steps_and_replay_without_proofs(self):
        binary = os.environ.get('DEEPSEEK_PRIVATE_PCS_BINARY')
        digest = os.environ.get('DEEPSEEK_PRIVATE_PCS_SHA256')
        if not binary or not digest:
            self.skipTest('set the current private PCS executable and approved SHA256')
        layout = current_layout()
        words = initial_words()
        with tempfile.TemporaryDirectory(prefix='genuine-private-journal-', dir='/private/tmp') as directory:
            parent = Path(directory)
            self.assertEqual(stat.S_IMODE(parent.stat().st_mode), 0o700)
            journal = parent / 'registration-and-two-steps.jsonl'
            environment = dict(os.environ)
            recorder = PrivateRecorderClient(journal,
                expected_source_sha256=source_fingerprints(), environment=environment)
            try:
                owner = p.NativePrivateOwner(binary, digest, environment=environment)
                try:
                    self.assert_status(owner, 0)
                    run = p.PrivateRun(owner, 'genuine-private-journal-test', layout, recorder,
                                       training_policy=p.REQUIRED_TRAINING_POLICY)
                    registration = run.register(words)
                    self.assertEqual(set(registration['objects']), set(p.INITIAL_ROLES))
                    self.assertEqual(len(registration['objects']), 9)
                    self.assertEqual(registration['protocol']['training_policy'], p.REQUIRED_TRAINING_POLICY)
                    self.assertEqual(len(run.receipts), 1)
                    self.assertEqual(run.before_step(1),
                                     {role: registration['roots'][role] for role in p.STATE_ROLES})
                    self.assert_status(owner, 9)

                    records = []
                    for step in (1, 2):
                        with self.subTest(step=step):
                            incoming = run.before_step(step)
                            self.assertEqual(len(run.receipts), step)
                            outgoing = {role: deepcopy(words[role]) for role in p.CHANGING_ROLES}
                            outgoing['masters'][0] += step
                            outgoing['m'][0] += step
                            outgoing['v'][0] += step
                            outgoing['counters'] = [step] * 3
                            outgoing['rng'][0] += step
                            outgoing['loader'][0] = step * 8
                            batch = [0] * p.ROLE_WORDS['batch']
                            batch[0] = step
                            record = run.commit_step(batch, outgoing, [0] * p.TRACE_WORDS)
                            self.assertEqual(record['incoming_roots'], incoming)
                            self.assertEqual(record['previous_digest'], p.public_digest(
                                registration if step == 1 else records[0]))
                            self.assertEqual(record['outgoing_roots']['lr'], registration['roots']['lr'])
                            self.assertEqual(set(record['outgoing_objects']), set(p.CHANGING_ROLES))
                            self.assertEqual(len(record['trace']['pages']), 10)
                            self.assertEqual(record['trace']['context']['incoming_roots'], incoming)
                            self.assertEqual(record['trace']['context']['outgoing_roots'], record['outgoing_roots'])
                            self.assertEqual(record['trace']['context']['batch_root'], record['batch']['aggregate_sha256'])
                            records.append(record)
                            self.assertEqual(len(run.receipts), step + 1)
                            self.assert_status(owner, 9 + 17 * step)

                    self.assertEqual(records[1]['incoming_roots'], records[0]['outgoing_roots'])
                    pages = [page['native'] for obj in descriptors(registration, records) for page in obj['pages']]
                    self.assertEqual(len(pages), 43)
                    self.assertEqual(len({page['root'] for page in pages}), 43)
                    for page in pages:
                        self.assertEqual({key: page[key] for key in p.NATIVE_FIELDS if key != 'root'}, {
                            'scheme': 'native-hiding-pcs-v1', 'variables': 15, 'hide': True,
                            'queries': 896, 'opening_cap': 5, 'dtype': 'u32',
                            'shape': [16384], 'logical_words': 16384,
                        })
                    expected = recorder.proof_expected()
                    self.assertEqual(expected['registration'], registration)
                    self.assertEqual(expected['records'], records)
                    self.assertEqual(expected['authority'], {
                        'registration_digest': p.public_digest(registration),
                        'record_digests': [p.public_digest(record) for record in records],
                    })
                    for index, receipt in enumerate(run.receipts):
                        self.assertEqual(receipt['step'], index)
                        self.assertEqual(receipt['kind'], 'registration' if index == 0 else 'step')
                        self.assertEqual(receipt['artifact_digest'], p.public_digest(
                            registration if index == 0 else records[index - 1]))
                        self.assertEqual(receipt['proof_status'], 'not-generated')
                        self.assertIs(receipt['whole_training_verified'], False)
                    self.assertEqual(run.finish_recording(), {
                        'recorded_steps': 2, 'proof_phase_ready': True,
                        'whole_training_verified': False,
                    })
                    self.assert_status(owner, 43, frozen=True)
                    with self.assertRaises(p.PrivateRegistrationError):
                        owner.commit_object('lr', words['lr'], p.object_context(run.run_id, 'lr'))
                    self.assert_status(owner, 43, frozen=True)
                finally:
                    owner.close()
                self.assertEqual(owner._process.returncode, 0)
            finally:
                recorder.close()
            self.assertEqual(recorder._process.returncode, 0)

            replayed = replay_journal(journal)
            self.assertEqual(replayed['registration'], registration)
            self.assertEqual(replayed['records'], records)
            self.assertEqual(replayed['journal_digest'], run.receipts[-1]['journal_digest'])
            self.assertIs(replayed['whole_training_verified'], False)
            self.assertIs(replayed['end_to_end_zero_knowledge_claim'], False)
            self.assertIs(expected['whole_training_verified'], False)
            events = [p.strict_loads(line) for line in journal.read_bytes().splitlines()]
            self.assertEqual([event['kind'] for event in events], ['registration', 'step', 'step'])
            self.assertEqual([event['step'] for event in events], [0, 1, 2])
            self.assertEqual(events[0]['previous_journal_digest'], '0' * 64)
            self.assertEqual(events[1]['previous_journal_digest'], p.public_digest(events[0]))
            self.assertEqual(events[2]['previous_journal_digest'], p.public_digest(events[1]))
            self.assertEqual(stat.S_IMODE(journal.stat().st_mode), 0o600)
            for key in ('words', 'words_hex', 'tokens', 'labels', 'loss_mask', 'handle', 'handles'):
                self.assertNotIn(('"' + key + '":').encode(), journal.read_bytes())
            with self.assertRaises(p.PrivateRegistrationError):
                owner.opening_status()  # Replay has not recreated a live owner.


if __name__ == '__main__':
    unittest.main()
