"""Opt-in five bounded numerical proofs over fresh actual CPU recordings.

Each fixed pilot gets its own actual two-step recording, fresh hiding owners and
all 43 original live handles, using the same freshly prepared fixture. The
independent Reader receives expected history obtained directly from the live
recorder. The production Python owner whitelist is deliberately unchanged.

Set DEEPSEEK_PRIVATE_NUMERICAL_PILOTS_CONFIG to an owner-only configuration.
No full-step, complete-trace or whole-training acceptance is implied by
a partial-pilot success. Only newly generated, independently verified proof
payloads are removed; receipts, byte counts and hashes remain owner-only.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time
import traceback
import unittest

from marin_fp8_cpu.deepseek_cpu import private_registration as p

_SPEC = importlib.util.spec_from_file_location('actual_cpu_integration_helpers',
        Path(__file__).with_name('tests_private_actual_training.py'))
_actual = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_actual)
require, read_json, write_json = _actual.require, _actual.read_json, _actual.write_json

PILOTS = (
    'native-rms-row0-step1', 'loss-row0-step1',
    'projection0-forward-dot00-step1', 'optimizer-coordinate0-step2',
    'state-handoff-master0',
)
MAX_PROOF_BYTES = 1 << 30
MAX_EVENTS = 128
FALSE_FLAGS = ('whole_training_verified', 'full_step_verified', 'whole_chain_verified',
               'all_trace_verified', 'end_to_end_zero_knowledge_claim')


def file_digest(path, *, private=False, limit=None):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(descriptor)
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1,
                'pilot file type or link policy rejected')
        if private:
            require(info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o600,
                    'pilot file private permissions rejected')
        if limit is not None:
            require(0 < info.st_size <= limit, 'pilot file byte cap rejected')
        digest = hashlib.sha256()
        with os.fdopen(descriptor, 'rb', closefd=False) as stream:
            for block in iter(lambda: stream.read(1 << 20), b''):
                digest.update(block)
        return digest.hexdigest(), info
    finally:
        os.close(descriptor)


def approved_reader(cfg):
    executable = p.approved_executable(cfg['reader_binary'], cfg['reader_sha256'])
    return str(executable)


def run_reader(binary, expected_path, argument, output, name):
    # The Reader is a new independent process. Diagnostics never reach stdout
    # of this driver and contain neither witness words nor original handles.
    log_path = output.prover_path() / f'{name}.stderr.private.txt'
    descriptor = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    started = time.perf_counter_ns()
    with os.fdopen(descriptor, 'wb') as log:
        result = subprocess.run([binary, str(expected_path), str(argument)],
                stdout=subprocess.PIPE, stderr=log, env=dict(os.environ), check=False)
    elapsed = time.perf_counter_ns() - started
    require(result.returncode == 0 and 0 < len(result.stdout) <= 4 << 20,
            'independent pilot Reader refused')
    value = json.loads(result.stdout)
    output.write_json(f'{name}.private.json', value)
    return value, elapsed


def partial_flags(value):
    require(value.get('partial_relation_only') is True, 'partial pilot scope flag missing')
    for key in FALSE_FLAGS:
        require(value.get(key) is False, 'partial pilot whole-computation claim rejected')


def after_recording(owner, recorder, run, trainer, output):
    """Trusted local callback; no new public owner RPC allowlist is introduced."""
    config_path = os.environ.get('DEEPSEEK_PRIVATE_NUMERICAL_PILOT_CONFIG')
    require(config_path is not None, 'private pilot callback configuration missing')
    cfg = read_json(config_path)
    require(set(cfg) == {'pilot', 'reader_binary', 'reader_sha256'},
            'private pilot callback configuration fields rejected')
    pilot = cfg['pilot']
    require(pilot in PILOTS, 'private pilot selector rejected')
    reader = approved_reader(cfg)
    expected = deepcopy(recorder.proof_expected())
    require(set(expected) == {'schema', 'authority', 'registration', 'records',
            'whole_training_verified', 'end_to_end_zero_knowledge_claim'},
            'live recorder expected history fields rejected')
    require(expected['registration'] == run.registration and expected['records'] == run.records,
            'live recorder expected history differs')
    expected['pilot'] = pilot
    expected_digest = hashlib.sha256(p.canonical_bytes(expected)).hexdigest()
    output.write_json('bounded-pilot-expected.private.json', expected)
    expected_path = output.prover_path() / 'bounded-pilot-expected.private.json'
    descriptors = _actual.all_descriptors(run.registration, run.records)
    originals = owner.original_handles(descriptors)
    require(len(originals) == 43 and len({item['root'] for item in originals}) == 43
            and len({item['handle'] for item in originals}) == 43,
            'all 43 live original owners required')
    before = owner.opening_status()
    require(before == {'retained_allocations': 43, 'opening_counts': [0] * 43,
                       'proof_phase_started': True}, 'fresh pilot original opening budget rejected')
    output.write_json('bounded-pilot-opening-status-before.private.json', before)

    plan, plan_ns = run_reader(reader, expected_path, '--plan', output, 'bounded-pilot-plan')
    require(plan.get('schema') == 'tiny792-private-bounded-numerical-pilot-plan-v1'
            and plan.get('planning_only') is True and plan.get('partial_relation_verified') is False
            and plan.get('whole_training_verified') is False
            and plan.get('end_to_end_zero_knowledge_claim') is False
            and plan.get('approved_expected_sha256') == expected_digest,
            'independent Reader fixed planning result rejected')
    metadata = plan['metadata']
    require(metadata.get('pilot') == pilot and metadata.get('partial_relation_only') is True
            and metadata.get('whole_training_verified') is False
            and metadata.get('full_step_verified') is False
            and metadata.get('all_trace_verified') is False
            and metadata.get('end_to_end_zero_knowledge_claim') is False
            and metadata.get('limits') == {'max_total_bytes': MAX_PROOF_BYTES, 'max_events': MAX_EVENTS}
            and 0 < plan['events'] <= MAX_EVENTS
            and 0 < plan['total_stream_byte_upper_bound'] <= MAX_PROOF_BYTES,
            'compiled fixed pilot limits or scope rejected')
    proof_path = output.prover_path() / f'{pilot}.dgstream'
    require(not proof_path.exists() and not proof_path.is_symlink(), 'pilot proof destination must be fresh')
    # Exact four-key RPC; expected is frozen recorder authority plus fixed ID.
    started = time.perf_counter_ns()
    produced = owner._request({'operation': 'prove_private_numerical_pilot',
            'expected': expected, 'originals': originals,
            'output_directory': str(output.prover_path())})
    owner_ns = time.perf_counter_ns() - started
    output.write_json('bounded-pilot-owner-result.private.json', produced)
    require(produced.get('schema') == 'tiny792-private-bounded-numerical-pilot-owner-result-v1'
            and produced.get('pilot') == pilot and produced.get('partial_relation_verified') is True
            and produced.get('approved_expected_sha256') == expected_digest
            and produced.get('metadata') == metadata,
            'original-owner pilot result rejected')
    partial_flags(produced)
    numerical = produced.get('numerical_check', {})
    require(numerical.get('numerical_constraints_valid') is True
            and numerical.get('different_words') == 0
            and numerical.get('compiled_packets_checked') == metadata['arithmetic_packets']
            and numerical.get('PCS_authenticated') is False
            and numerical.get('cryptographic_proof_verified') is False,
            'pilot numerical precheck scope rejected')
    require(produced.get('modified_captured_output_rejected_numerically') is True
            and produced.get('truncated_genuine_stream_rejected') is True
            and produced.get('changed_stream_magic_rejected') is True
            and produced.get('physical_EOF_verified') is True,
            'pilot required negative controls or EOF check missing')
    digest, proof_info = file_digest(proof_path, private=True, limit=MAX_PROOF_BYTES)
    require(produced.get('proof_bytes') == proof_info.st_size
            and produced.get('proof_sha256') == digest,
            'original-owner actual proof bytes or checksum differ')
    verified, reader_ns = run_reader(reader, expected_path, proof_path, output, 'bounded-pilot-independent-reader')
    require(verified.get('schema') == 'tiny792-private-bounded-numerical-pilot-reader-result-v1'
            and verified.get('partial_relation_verified') is True
            and verified.get('independent_verification') is True
            and verified.get('actual_stream_bytes_verified') is True
            and verified.get('physical_EOF_verified') is True
            and verified.get('approved_expected_sha256') == expected_digest
            and verified.get('metadata') == metadata
            and verified.get('proof_bytes') == proof_info.st_size
            and verified.get('proof_sha256') == digest,
            'independent actual-byte Reader result rejected')
    partial_flags(verified)
    for key, expected_value in (
            ('events_verified', metadata['events']),
            ('arithmetic_packets_verified', metadata['arithmetic_packets']),
            ('anchors_verified', metadata['original_anchors'])):
        require(produced.get(key) == expected_value and verified.get(key) == expected_value,
                'complete bounded pilot inventory differs')
    after = owner.opening_status()
    require(after['retained_allocations'] == 43 and after['proof_phase_started'] is True
            and len(after['opening_counts']) == 43
            and all(type(count) is int and 0 <= count <= 5 for count in after['opening_counts'])
            and produced.get('original_opening_counts_before') == before['opening_counts']
            and produced.get('original_opening_counts_after') == after['opening_counts']
            and any(count > 0 for count in after['opening_counts']),
            'original-owner cumulative opening budget or use rejected')
    output.write_json('bounded-pilot-opening-status-after.private.json', after)

    # Retain receipts/metrics first, then unlink exactly this new verified proof.
    retention = {'schema': 'tiny792-private-verified-pilot-payload-retention-v1',
            'pilot': pilot, 'proof_bytes': proof_info.st_size, 'proof_sha256': digest,
            'independent_actual_byte_verification_succeeded': True,
            'new_proof_payload_removed_after_verification': True,
            'receipts_and_metrics_retained': True, 'other_files_removed': False}
    metrics = {'schema': 'tiny792-private-numerical-pilot-metrics-v1', 'pilot': pilot,
            'proof_bytes': proof_info.st_size, 'events_verified': metadata['events'],
            'arithmetic_packets_verified': metadata['arithmetic_packets'],
            'anchors_verified': metadata['original_anchors'], 'original_live_pages': 43,
            'maximum_opening_count': max(after['opening_counts']),
            'reader_plan_ns': plan_ns, 'owner_production_and_selfcheck_ns': owner_ns,
            'independent_reader_ns': reader_ns, 'partial_relation_verified': True,
            'whole_training_verified': False, 'end_to_end_zero_knowledge_claim': False}
    output.write_json('bounded-pilot-metrics.private.json', metrics)
    current = proof_path.stat(follow_symlinks=False)
    require((current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns) ==
            (proof_info.st_dev, proof_info.st_ino, proof_info.st_size, proof_info.st_mtime_ns)
            and stat.S_ISREG(current.st_mode) and stat.S_IMODE(current.st_mode) == 0o600
            and current.st_nlink == 1, 'verified new proof path changed before removal')
    proof_path.unlink()
    directory_fd = os.open(output.prover_path(), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    output.write_json('bounded-pilot-proof-retention.private.json', retention)
    return {'schema': 'tiny792-private-actual-bounded-pilot-callback-v1', 'pilot': pilot,
            'partial_relation_only': True, 'partial_relation_verified': True,
            'independent_reader_verified': True, 'all_43_original_handles_supplied': True,
            'fresh_original_owners_for_this_pilot': True, 'original_opening_cap_respected': True,
            'verified_new_proof_payload_removed': True, 'receipts_and_metrics_retained': True,
            **{key: False for key in FALSE_FLAGS}}


def gate_configuration(path):
    cfg = read_json(path)
    required = {'fixture_vault', 'output_parent', 'ozaki_binary', 'ozaki_sha256',
                'pcs_binary', 'pcs_sha256', 'reader_binary', 'reader_sha256', 'baseline_recording'}
    require(set(cfg) == required, 'actual bounded pilot driver configuration fields rejected')
    for key in ('fixture_vault', 'output_parent', 'ozaki_binary', 'pcs_binary', 'reader_binary', 'baseline_recording'):
        require(type(cfg[key]) is str and Path(cfg[key]).is_absolute(), 'pilot driver path rejected')
    require(stat.S_IMODE(Path(cfg['output_parent']).stat().st_mode) == 0o700,
            'pilot driver output parent rejected')
    return cfg


def run_one_pilot(config_path, pilot):
    cfg = gate_configuration(config_path)
    require(pilot in PILOTS, 'bounded pilot fixed selector rejected')
    parent = Path(cfg['output_parent'])
    worker_cfg = {key: cfg[key] for key in ('fixture_vault', 'output_parent',
        'ozaki_binary', 'ozaki_sha256', 'pcs_binary', 'pcs_sha256')}
    worker_cfg['callback_file'] = str(Path(__file__).resolve())
    worker_path = parent / f'{pilot}.worker-config.private.json'
    callback_path = parent / f'{pilot}.callback-config.private.json'
    write_json(worker_path, worker_cfg)
    write_json(callback_path, {key: value for key, value in (
        ('pilot', pilot), ('reader_binary', cfg['reader_binary']), ('reader_sha256', cfg['reader_sha256']))})
    env = dict(os.environ)
    env['DEEPSEEK_PRIVATE_NUMERICAL_PILOT_CONFIG'] = str(callback_path)
    log_path = parent / f'{pilot}.worker.log.private.txt'
    descriptor = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, 'wb') as log:
        process = subprocess.run([sys.executable, str(Path(_actual.__file__).resolve()),
                '--record-worker', str(worker_path), pilot],
                env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    require(process.returncode == 0, 'actual pilot worker failed; inspect owner-only log')
    output = parent / pilot
    repeatability = _actual.compare_recordings(cfg['baseline_recording'], output)
    write_json(output / 'actual-vs-gate3-numerical-comparison.private.json', repeatability)
    result = read_json(output / 'targeted-proofs.private.json')['bounded_callback']
    require(result['pilot'] == pilot and result['independent_reader_verified'] is True,
            'actual bounded pilot callback result missing')
    require(not (output / f'{pilot}.dgstream').exists(), 'verified proof payload unexpectedly retained')
    write_json(parent / f'{pilot}.completed.private.json', result)
    return result


class ActualOriginalOwnerNumericalPilotTests(unittest.TestCase):
    def test_five_fixed_partial_pilots_on_fresh_actual_cpu_recordings(self):
        config = os.environ.get('DEEPSEEK_PRIVATE_NUMERICAL_PILOTS_CONFIG')
        if not config:
            self.skipTest('set the owner-only bounded numerical pilot configuration')
        for pilot in PILOTS:
            with self.subTest(pilot=pilot):
                result = run_one_pilot(config, pilot)
                self.assertIs(result['partial_relation_verified'], True)
                self.assertIs(result['whole_training_verified'], False)


if __name__ == '__main__':
    try:
        if len(sys.argv) == 4 and sys.argv[1] == '--run-one':
            run_one_pilot(sys.argv[2], sys.argv[3])
            print('Actual bounded numerical pilot independently verified.')
        else:
            unittest.main()
    except Exception:
        # The launcher routes this only into a new 0600 private diagnostics log.
        traceback.print_exc()
        raise SystemExit(2)
