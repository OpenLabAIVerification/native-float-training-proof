"""Opt-in genuine CPU training -> hiding PCS -> recorder -> replay integration.

Unlike the synthetic storage-canary integration, every committed numerical word
comes from two actual current-reference CPU updates. Each pair runs in two new
Python processes with the same freshly prepared fixture. Comparisons exclude
random hiding roots, run IDs, process IDs and timings. No proof is generated.

Set DEEPSEEK_PRIVATE_ACTUAL_CONFIG to an owner-only JSON configuration with
fixture_vault, output_parent, ozaki_binary, ozaki_sha256, pcs_binary, pcs_sha256.
The fixture must have been freshly prepared by private_fixture_prepare in this
pinned environment. All captures and diagnostics remain inside output_parent.
"""
from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import traceback
import unittest

from marin_fp8_cpu.deepseek_cpu import private_registration as p
from marin_fp8_cpu.deepseek_cpu.private_verifier import replay_journal, source_fingerprints

PLAN_SHA256 = 'd3c28f48c36fcd80c25c6e784587a330ff583e42a874e8dab76da856998b414d'
LAYOUT_SHA256 = '8e29e2611a0d40664abb2442820fa1186140d5674c0899cd9b44e60ebd9feeb6'
PROFILE = 'deepseek-v3-inspired-ozaki-cpu-fp32-moments-s8-v2'


def require(condition, message):
    if not condition:
        # Fixed messages deliberately avoid repr of private values.
        raise AssertionError(message)


def read_json(path):
    path = Path(path)
    info = path.stat(follow_symlinks=False)
    require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid()
            and stat.S_IMODE(info.st_mode) == 0o600 and info.st_nlink == 1,
            'private file permissions rejected')
    return json.loads(path.read_text())


def write_json(path, value):
    raw = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def configuration(path):
    cfg = read_json(path)
    required = {'fixture_vault', 'output_parent', 'ozaki_binary', 'ozaki_sha256',
                'pcs_binary', 'pcs_sha256'}
    require(required <= cfg.keys() <= required | {'callback_file'}, 'configuration fields rejected')
    for key in ('fixture_vault', 'output_parent', 'ozaki_binary', 'pcs_binary'):
        require(type(cfg[key]) is str and Path(cfg[key]).is_absolute(), 'configuration path rejected')
    info = Path(cfg['output_parent']).stat()
    require(stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o700,
            'private output parent rejected')
    return cfg


def all_descriptors(registration, records):
    descriptors = list(registration['objects'].values())
    for record in records:
        descriptors.extend(record['outgoing_objects'].values())
        descriptors.extend((record['batch'], record['trace']))
    return descriptors


def snapshot_native_compiled_step(trainer, output):
    """Retain the executed native update executable, never the replay program."""
    import hashlib
    import jax
    import jaxlib
    import platform
    from jax.extend import backend

    require(trainer._compiled is not None, 'native compiled update unavailable')
    executable = trainer._compiled.compiled
    text = executable.as_text()
    require(type(text) is str and bool(text), 'native compiled update HLO unavailable')
    raw = text.encode('utf-8')
    path = output.prover_path() / 'native-compiled-step-hlo.private.txt'
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    client = backend.get_backend()
    identity = {
        'schema': 'tiny792-private-native-compiled-step-runtime-audit-v1',
        'snapshot_source': 'PrivateCPUTrainer._compiled.compiled.as_text',
        'actual_executed_native_training_step': True,
        'augmented_replay_executable': False,
        'hlo_bytes': len(raw), 'hlo_sha256': hashlib.sha256(raw).hexdigest(),
        'host': dict(platform.uname()._asdict()),
        'python_executable': sys.executable, 'python_version': sys.version,
        'jax_version': jax.__version__, 'jaxlib_version': jaxlib.__version__,
        'default_backend': jax.default_backend(),
        'backend_platform': client.platform,
        'backend_platform_version': getattr(client, 'platform_version', None),
        'backend_runtime_type': getattr(client, 'runtime_type', None),
        'backend_client_type': type(client).__module__ + '.' + type(client).__qualname__,
        'devices': [{'platform': device.platform, 'device_kind': device.device_kind,
                     'id': device.id, 'process_index': device.process_index}
                    for device in jax.devices()],
        'jax_enable_x64': bool(jax.config.jax_enable_x64),
        'pinned_environment': {name: os.environ.get(name) for name in (
            'JAX_PLATFORMS', 'JAX_ENABLE_X64', 'XLA_FLAGS', 'RAYON_NUM_THREADS',
            'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS', 'JAX_ENABLE_COMPILATION_CACHE')},
    }
    output.write_json('native-compiled-step-runtime.private.json', identity)
    return {'native_training_step_hlo_snapshot_retained_privately': True,
            'runtime_host_backend_identity_retained_privately': True,
            'augmented_replay_used_for_hlo_snapshot': False}


def audit_live(owner, recorder, run, trainer, output):
    native_audit = snapshot_native_compiled_step(trainer, output)
    require(owner._process.poll() is None and recorder._process.poll() is None,
            'original owner or recorder unavailable')
    require(len({os.getpid(), owner._process.pid, recorder._process.pid,
                 trainer.server.process.pid}) == 4, 'independent processes rejected')
    require(owner.opening_status() == {'retained_allocations': 43,
                'opening_counts': [0] * 43, 'proof_phase_started': True},
            'unexpected openings before bounded proof phase')
    require(len(run.receipts) == 3, 'independent receipts missing')
    for i, receipt in enumerate(run.receipts):
        artifact = run.registration if i == 0 else run.records[i - 1]
        require(receipt['step'] == i and receipt['kind'] == ('registration' if i == 0 else 'step')
                and receipt['artifact_digest'] == p.public_digest(artifact)
                and receipt['proof_status'] == 'not-generated'
                and receipt['whole_training_verified'] is False,
                'independent receipt binding rejected')
    output.write_json('recorder-receipts.private.json', run.receipts)
    return {'schema': 'tiny792-actual-live-recording-audit-v1',
            'original_pcs_owner_live': True, 'independent_recorder_live': True,
            'separate_ozaki_process_live': True, 'genuine_hiding_pages': 43,
            'all_opening_counts_before_callback_zero': True,
            'receipt_count': 3, 'proof_generated_by_audit': False, **native_audit}


def record_worker(cfg, output_name):
    import jax
    import numpy as np
    from marin_fp8_cpu.deepseek_cpu.private_runner import record_private_training
    from marin_fp8_cpu.deepseek_cpu.provenance import verify_reference

    verify_reference()
    require(jax.default_backend() == 'cpu' and not jax.config.jax_enable_x64,
            'pinned CPU policy rejected')
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('data',),
                            axis_types=(jax.sharding.AxisType.Explicit,))
    callback = None
    if cfg.get('callback_file'):
        spec = importlib.util.spec_from_file_location('bounded_actual_callback', cfg['callback_file'])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        callback = module.after_recording

    def after_recording(owner, recorder, run, trainer, output):
        audit = audit_live(owner, recorder, run, trainer, output)
        if callback is not None:
            audit['bounded_callback'] = callback(owner, recorder, run, trainer, output)
        return audit

    output_path = Path(cfg['output_parent']) / output_name
    with jax.set_mesh(mesh):
        status = record_private_training(cfg['fixture_vault'], output_path,
                ozaki_binary=cfg['ozaki_binary'], ozaki_sha256=cfg['ozaki_sha256'],
                pcs_binary=cfg['pcs_binary'], pcs_sha256=cfg['pcs_sha256'],
                recorder_source_sha256=source_fingerprints(), environment=dict(os.environ),
                after_recording=after_recording, training_policy=p.REQUIRED_TRAINING_POLICY)
    write_json(output_path / 'recording-status.private.json', status)
    result = check_recording(cfg['fixture_vault'], output_path)
    write_json(output_path / 'actual-integration-check.private.json', result)
    return result


def state_words(state):
    from marin_fp8_cpu.deepseek_cpu.private_data_words import encode_loader_words
    return {role: encode_loader_words(state[role]) if role == 'loader'
            else p.tensor_words(state[role], role) for role in p.STATE_ROLES}


def recipe_words(payload):
    def fword(value):
        return struct.unpack('<I', struct.pack('<f', value))[0]
    return [payload['entropy']['training_seed_u32'],
            int(payload['initial_state']['lr']['words_hex'][0], 16),
            *[fword(x) for x in (.9, .95, .1, 1e-8, 1.)]] + [0] * 57


def check_recording(vault, directory):
    from marin_fp8_cpu.deepseek_cpu.private_data_words import encode_dataset_words, encode_batch_words
    from marin_fp8_cpu.deepseek_cpu.private_fixture import load_private_fixture
    from marin_fp8_cpu.deepseek_cpu.trace_commitment import layout_sha256

    directory = Path(directory)
    require(stat.S_IMODE(directory.stat().st_mode) == 0o700, 'capture directory permissions rejected')
    for path in directory.iterdir():
        if path.is_file():
            require(stat.S_IMODE(path.stat().st_mode) == 0o600, 'capture file permissions rejected')
    fixture = load_private_fixture(vault).private_payload()
    initial = read_json(directory / 'initial.private.json')
    steps = [read_json(directory / f'step-{i}.private.json') for i in (1, 2)]
    registration = read_json(directory / 'registration-public.json')
    records = read_json(directory / 'step-records-public.json')
    expected = read_json(directory / 'expected-public-history.json')
    roots = read_json(directory / 'original-root-messages.private.json')['roots']
    receipts = read_json(directory / 'recorder-receipts.private.json')
    status = read_json(directory / 'recording-status.private.json')
    audit = read_json(directory / 'targeted-proofs.private.json')
    replayed = replay_journal(directory / 'notary.journal')
    require(initial == fixture['initial_state'], 'fixture initial state differs')
    require(steps[0]['incoming'] == initial and steps[1]['incoming'] == steps[0]['outgoing'],
            'actual state handoff differs')
    require(len(records) == 2 and expected['registration'] == registration
            and expected['records'] == records and replayed['registration'] == registration
            and replayed['records'] == records, 'durable public history differs')
    require(expected['authority'] == {'registration_digest': p.public_digest(registration),
            'record_digests': [p.public_digest(r) for r in records]}, 'recording authority differs')
    require(replayed['journal_digest'] == receipts[-1]['journal_digest'], 'journal receipt chain differs')
    require(records[1]['incoming_roots'] == records[0]['outgoing_roots'], 'root handoff differs')
    require(registration['protocol']['profile_id'] == PROFILE
            and registration['protocol']['schema'] == p.TRAINING_PROTOCOL_SCHEMA
            and registration['protocol']['training_policy'] == p.REQUIRED_TRAINING_POLICY
            and registration['protocol']['trace_layout_sha256'] == LAYOUT_SHA256,
            'current profile identity differs')
    for i, capture in enumerate(steps, 1):
        require(capture['step'] == i and capture['batch'] == fixture['batches'][i - 1],
                'actual batch differs from fresh fixture')
        require(capture['outgoing']['counters']['words_hex'] == [f'{i:08x}'] * 3,
                'actual completed-step counters differ')
        require(capture['incoming']['masters'] != capture['outgoing']['masters'],
                'actual parameter update absent')
        require(any(int(word, 16) & 0x7fffffff for word in capture['gradients']['words_hex']),
                'actual gradient capture absent')
        trace = capture['trace']
        require(len(trace['layout']['entries']) == 1949 and len(trace['words']) == p.TRACE_WORDS
                and trace['layout']['plan_sha256'] == PLAN_SHA256
                and layout_sha256(trace['layout']) == LAYOUT_SHA256,
                'actual current trace geometry differs')
        provenance = trace['provenance']
        require(provenance['baseline_endpoint_bit_equal'] is True
                and provenance['host_callback_replays_checked'] is True
                and provenance['original_native_internal_trace'] is False
                and provenance['complete_preoptimization_scratch'] is False
                and provenance['cryptographic_proof_generated'] is False,
                'same-step replay claim flags differ')
        require(capture['ozaki_calls_with_replay'] >= 21, 'actual Ozaki calls absent')
        require(records[i - 1]['trace']['context']['incoming_roots'] == records[i - 1]['incoming_roots']
                and records[i - 1]['trace']['context']['outgoing_roots'] == records[i - 1]['outgoing_roots'],
                'trace commitment endpoint context differs')

    # Reconstruct every original committed page from actual captured values.
    expected_root_messages = {}
    def retain(descriptor, role, words):
        for page in descriptor['pages']:
            index = page['index']
            chunk = words[index * p.PAGE_DATA_WORDS:(index + 1) * p.PAGE_DATA_WORDS]
            message = p.page_prefix(descriptor['context'], role, index) + chunk + [0] * (p.PAGE_DATA_WORDS - len(chunk))
            expected_root_messages[page['native']['root']] = message
    words = state_words(initial)
    words.update(recipe=recipe_words(fixture), dataset=encode_dataset_words(fixture))
    for role, values in words.items():
        retain(registration['objects'][role], role, values)
    for capture, record in zip(steps, records):
        outgoing = state_words(capture['outgoing'])
        for role in p.CHANGING_ROLES:
            retain(record['outgoing_objects'][role], role, outgoing[role])
        retain(record['batch'], 'batch', encode_batch_words(capture['batch']))
        retain(record['trace'], 'trace', capture['trace']['words'])
    require(roots == expected_root_messages and len(roots) == 43, 'original actual page words differ')
    pages = [page['native'] for descriptor in all_descriptors(registration, records) for page in descriptor['pages']]
    require(len(pages) == 43 and len({page['root'] for page in pages}) == 43,
            'genuine hiding page inventory differs')
    for page in pages:
        require({key: page[key] for key in p.NATIVE_FIELDS if key != 'root'} == {
            'scheme': 'native-hiding-pcs-v1', 'variables': 15, 'hide': True,
            'queries': 896, 'opening_cap': 5, 'dtype': 'u32', 'shape': [16384],
            'logical_words': 16384}, 'current native hiding page metadata differs')
    journal = (directory / 'notary.journal').read_bytes()
    for key in ('words', 'words_hex', 'tokens', 'labels', 'loss_mask', 'handle', 'handles'):
        require(('"' + key + '":').encode() not in journal, 'private content entered recorder journal')
    events = [p.strict_loads(line) for line in journal.splitlines()]
    require([e['kind'] for e in events] == ['registration', 'step', 'step']
            and [e['step'] for e in events] == [0, 1, 2], 'journal ordering differs')
    require(events[0]['previous_journal_digest'] == '0' * 64
            and events[1]['previous_journal_digest'] == p.public_digest(events[0])
            and events[2]['previous_journal_digest'] == p.public_digest(events[1]),
            'durable journal digest chain differs')
    require(status['whole_training_verified'] is False and expected['whole_training_verified'] is False
            and replayed['whole_training_verified'] is False
            and status['end_to_end_zero_knowledge_claim'] is False
            and replayed['end_to_end_zero_knowledge_claim'] is False,
            'recording-only claim boundaries differ')
    require(audit['all_opening_counts_before_callback_zero'] is True
            and audit['proof_generated_by_audit'] is False, 'unexpected proof operation during recording audit')
    return {'schema': 'tiny792-actual-recording-integration-result-v1',
            'actual_current_reference_cpu_updates': 2, 'same_step_endpoint_checked_replays': 2,
            'genuine_hiding_pages_bound_to_actual_values': 43, 'independent_receipts': 3,
            'durable_journal_replay_matches': True, 'private_permissions_verified': True,
            'whole_training_verified': False, 'end_to_end_zero_knowledge_claim': False}


def numerical_capture(capture):
    result = deepcopy(capture)
    result.pop('seconds')
    # Independent callbacks can finish in either order; retain every complete
    # numerical packet and its multiplicity, while normalizing diagnostic order.
    result['projection_components_with_replay'] = sorted(
        result['projection_components_with_replay'],
        key=lambda item: (item['projection'], item['component'],
                          json.dumps(item, sort_keys=True, separators=(',', ':'))))
    return result


def compare_recordings(first, second):
    first, second = Path(first), Path(second)
    require(read_json(first / 'initial.private.json') == read_json(second / 'initial.private.json'),
            'fresh-process initial numerical state differs')
    compared_trace_words = 0
    for i in (1, 2):
        a = numerical_capture(read_json(first / f'step-{i}.private.json'))
        b = numerical_capture(read_json(second / f'step-{i}.private.json'))
        require(a == b, 'fresh-process actual numerical capture differs')
        compared_trace_words += len(a['trace']['words'])
    # Commitment randomness and timing intentionally never enter this equality.
    return {'schema': 'tiny792-actual-fresh-process-repeatability-v1',
            'fresh_processes': 2, 'same_fixture_and_initial_state': True,
            'actual_steps_bit_equal': 2, 'trace_words_compared': compared_trace_words,
            'hiding_roots_and_timings_excluded': True,
            'projection_event_inventory_compared_as_multiset': True,
            'projection_event_order_key': ['projection', 'component', 'full-canonical-event'],
            'tensor_axes_and_fixed_semantic_trace_order_preserved': True,
            'all_projection_event_numerical_contents_and_multiplicities_compared': True,
            'whole_training_verified': False, 'end_to_end_zero_knowledge_claim': False}


def run_pair(config_path):
    cfg = configuration(config_path)
    require(not cfg.get('callback_file'), 'pair integration admits recording without proof callback only')
    parent = Path(cfg['output_parent'])
    for name in ('run-1', 'run-2'):
        log = parent / f'{name}.log.private.txt'
        fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'wb') as stream:
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                    '--record-worker', str(Path(config_path).resolve()), name],
                    stdout=stream, stderr=subprocess.STDOUT, env=dict(os.environ), check=False)
        require(result.returncode == 0, 'actual recording worker failed; inspect private log')
        write_json(parent / f'{name}.complete.json', {'completed': True, 'recorded_steps': 2})
    result = compare_recordings(parent / 'run-1', parent / 'run-2')
    write_json(parent / 'fresh-process-comparison.private.json', result)
    return result


class GenuineActualCPUTrainingJournalTests(unittest.TestCase):
    def test_two_fresh_actual_cpu_recordings_bind_real_pages_and_replay(self):
        config = os.environ.get('DEEPSEEK_PRIVATE_ACTUAL_CONFIG')
        if not config:
            self.skipTest('set owner-only actual training integration configuration')
        result = run_pair(config)
        self.assertTrue(result['actual_steps_bit_equal'] == 2)
        self.assertTrue(result['trace_words_compared'] == 2 * p.TRACE_WORDS)
        self.assertIs(result['whole_training_verified'], False)


if __name__ == '__main__':
    try:
        if len(sys.argv) == 4 and sys.argv[1] == '--record-worker':
            record_worker(configuration(sys.argv[2]), sys.argv[3])
            print('Actual private CPU recording and journal checks passed.')
        elif len(sys.argv) == 3 and sys.argv[1] == '--run-pair':
            run_pair(sys.argv[2])
            print('Actual private CPU pair and repeatability checks passed.')
        else:
            unittest.main()
    except Exception:
        # When invoked by run_pair, this goes only to its 0600 private log.
        traceback.print_exc()
        raise SystemExit(2)
