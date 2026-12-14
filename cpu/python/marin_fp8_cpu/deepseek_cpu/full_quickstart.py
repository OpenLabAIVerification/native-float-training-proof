"""Trusted launcher for the existing private 792/S8/two-step CPU relation.

Use the checked-in shell wrapper to select the pinned CPU environment. This
module changes no arithmetic or proof relation. Preflight is read-only and
never starts training, commitments, a recorder, or a Rust proof executable.
A real run streams its proof directly to the recorder's own pinned verifier;
no proof archive is retained. Only that independent Reader can supply success.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import time
import traceback

RELATION_ID = 'tiny792-private-s8-fp32-given-W0-two-step-custom-vjp-v2'
CENSUS = {
    'required_components': 126, 'arithmetic_packets': 9978, 'events': 70448,
    'original_allocations': 43, 'original_anchors': 650519,
    'required_interfaces_closed': True,
}
BINARY_PATHS = {
    'deepseek_ozaki_server': 'examples/deepseek_ozaki_server',
    'deepseek_private_trace_pcs': 'examples/deepseek_private_trace_pcs',
    'deepseek_private_training_check': 'examples/deepseek_private_training_check',
    'deepseek_private_training_verify': 'deepseek_private_training_verify',
}
MAX_CHILD_JSON_BYTES = 4 << 20


class QuickstartError(ValueError):
    """Fixed labels only; private diagnostics stay inside the output bundle."""


def _require(condition, label):
    if not condition:
        raise QuickstartError(label)


def _utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _sha_file(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, 'rb') as stream:
        _require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), 'regular file required')
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _paths(args):
    from .private_fixture import _absolute_path, _open_directory
    vault, output = map(_absolute_path, (args.vault, args.output))
    binary_dir = Path(os.path.abspath(args.bin_dir))
    _require(output.name not in ('', '.', '..'), 'fresh output name required')
    parent_fd = _open_directory(output.parent)
    try:
        try:
            os.stat(output.name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise QuickstartError('output must not already exist')
    finally:
        os.close(parent_fd)
    _require(binary_dir.resolve(strict=True) == binary_dir and binary_dir.is_dir(),
             'binary directory must be a real absolute directory')
    return vault, output, binary_dir


def _binaries(binary_dir):
    from .private_registration import approved_executable
    result = {}
    for name, relative in BINARY_PATHS.items():
        path = binary_dir / relative
        digest = _sha_file(path)
        approved_executable(path, digest)
        result[name] = {'path': str(path), 'sha256': digest}
    return result


def _source_snapshot():
    """Record current public implementation bytes, without reading old runs."""
    root = Path(__file__).resolve().parents[3]
    files = [root / name for name in (
        'Cargo.toml', 'Cargo.lock', 'prover/Cargo.toml', 'prover/build.rs',
        'verifier/zkml-reduction/Cargo.toml', 'verifier/zkml-verifier/Cargo.toml')]
    for relative in ('prover/src', 'prover/examples', 'verifier/zkml-reduction/src',
                     'verifier/zkml-verifier/src'):
        files.extend((root / relative).rglob('*.rs'))
    files.extend(Path(__file__).resolve().parent.glob('*.py'))
    return {str(path.relative_to(root)): _sha_file(path) for path in sorted(set(files))}


def _inspect(vault, binary_dir):
    _require(not any(name in os.environ for name in
                     ('ZKML_HIDE_SEEDS', 'ZKML_PRIVATE_TRAINING_OUTPUT_FD')),
             'inherited hiding seed or training pipe controls are forbidden')
    from .private_fixture import load_private_fixture
    from .private_registration import REQUIRED_TRAINING_POLICY
    from .private_verifier import source_fingerprints
    from .provenance import verify_reference
    _require(REQUIRED_TRAINING_POLICY['relation_id'] == RELATION_ID
             and REQUIRED_TRAINING_POLICY['required_components'] == CENSUS['required_components'],
             'current complete relation required')
    # This existing source/runtime audit also checks the original external Marin
    # checkout with Git. It executes no training step or Rust proof binary.
    provenance = verify_reference()
    import jax
    jax.config.update('jax_enable_compilation_cache', False)
    _require(jax.default_backend() == 'cpu' and not jax.config.jax_enable_x64
             and len(jax.devices()) == 1
             and jax.config.jax_default_prng_impl == 'threefry2x32'
             and jax.config.jax_threefry_partitionable,
             'pinned single-device CPU policy required')
    load_private_fixture(vault)  # Strict owner/0700/0600/schema checks; no export.
    return {'schema': 'tiny792-private-full-quickstart-pins-v1',
            'relation_id': RELATION_ID, 'census': dict(CENSUS),
            'binaries': _binaries(binary_dir),
            'recorder_source_sha256': source_fingerprints(),
            'source_files': _source_snapshot(), 'reference': provenance}


def _recheck(pins):
    from .private_registration import approved_executable
    from .private_verifier import source_fingerprints
    _require(source_fingerprints() == pins['recorder_source_sha256'],
             'recorder source identity changed')
    _require(_source_snapshot() == pins['source_files'], 'current source identity changed')
    for item in pins['binaries'].values():
        approved_executable(item['path'], item['sha256'])


def _new_bundle(path):
    from .private_fixture import _open_directory, _directory_policy
    parent_fd = _open_directory(path.parent)
    descriptor = None
    try:
        os.mkdir(path.name, 0o700, dir_fd=parent_fd)
        descriptor = os.open(path.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                             dir_fd=parent_fd)
        _directory_policy(descriptor, private=True)
        os.fsync(parent_fd)
        return descriptor
    except BaseException:
        if descriptor is not None:
            os.close(descriptor)
        raise
    finally:
        os.close(parent_fd)


@contextmanager
def _redirect_diagnostics(path=None):
    """Capture both output FDs privately, or discard read-only preflight output."""
    if path is None:
        descriptor = os.open(os.devnull, os.O_WRONLY)
    else:
        descriptor = os.open(path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    saved = [os.dup(1), os.dup(2)]
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(descriptor, 1)
        os.dup2(descriptor, 2)
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for fd in (*saved, descriptor):
            os.close(fd)


def _status(control, phase, **items):
    value = {'phase': phase,
             'updated_utc': _utc(), 'whole_training_verified': False,
             'whole_chain_verified': False, 'end_to_end_zero_knowledge_claim': False, **items,
             'schema': 'tiny792-private-full-run-status-v1'}
    path = control.prover_path()
    descriptor = os.open(path / 'status.next.json',
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, 'w') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(path / 'status.next.json', path / 'status.json')
    directory_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _child_json(arguments, *, timeout):
    import subprocess
    result = subprocess.run(arguments, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=timeout, check=False)
    if result.stderr:
        os.write(2, result.stderr)
    _require(result.returncode == 0 and 0 < len(result.stdout) <= MAX_CHILD_JSON_BYTES,
             'private numerical check or planning process refused')
    return json.loads(result.stdout)


def _check_plan(plan):
    _require(plan.get('schema') == 'tiny792-private126-required-training-plan-v1'
             and plan.get('planning_only') is True and plan.get('verified') is False,
             'complete registered plan required')
    for key, value in CENSUS.items():
        _require(type(plan.get(key)) is type(value) and plan[key] == value,
                 'archived complete inventory changed')
    for name in ('whole_training_verified', 'declared_training_relation_verified',
                 'end_to_end_zero_knowledge_claim', 'full_chain_run'):
        _require(plan.get(name) is False, 'planning is not training acceptance')


def _check_openings(value, *, unopened=False):
    counts = value.get('opening_counts')
    _require(value.get('retained_allocations') == 43
             and value.get('proof_phase_started') is True
             and type(counts) is list and len(counts) == 43
             and all(type(n) is int and 0 <= n <= (0 if unopened else 5) for n in counts),
             'original owner lifetime opening budget refused')


def _check_receipts(reader, producer, started, plan):
    _require(reader.get('schema') == 'tiny792-private126-required-training-reader-summary-v1'
             and reader.get('relation_id') == RELATION_ID
             and producer.get('schema') == 'tiny792-private126-producer-self-check-summary-v1'
             and producer.get('relation_id') == RELATION_ID,
             'current complete independent Reader required')
    for name in ('required_interfaces_closed', 'independent_verification',
                 'actual_stream_bytes_verified', 'physical_EOF_verified',
                 'declared_training_relation_verified', 'whole_training_verified',
                 'full_step_verified', 'whole_chain_verified'):
        _require(reader.get(name) is True, 'independent complete acceptance missing')
    for name in ('all_trace_verified', 'raw_code_and_i64_capture_bridge_verified',
                 'seed_to_w0_verified', 'end_to_end_zero_knowledge_claim'):
        _require(reader.get(name) is False, 'unsupported complete-run claim')
    for name in ('verified', 'independent_verification', 'declared_training_relation_verified',
                 'whole_training_verified', 'full_chain_run', 'end_to_end_zero_knowledge_claim'):
        _require(producer.get(name) is False, 'producer selfcheck is not independent acceptance')
    _require(producer.get('pipe_write_end_closed') is True,
             'producer must close the stream before final EOF verification')
    for name in ('expected_sha256', 'graph_sha256', 'plan_sha256', 'proof_sha256', 'proof_bytes'):
        _require(reader.get(name) == producer.get(name), 'producer and Reader identity disagree')
    _require(reader['expected_sha256'] == started.get('expected_sha256'),
             'independent recorder expected authority changed')
    _require(reader['graph_sha256'] == plan.get('graph_sha256')
             and reader['plan_sha256'] == plan.get('plan_sha256'),
             'independent Reader and registered plan disagree')
    _require(reader.get('required_components') == 126 and producer.get('required_components') == 126
             and reader.get('events_verified') == plan['events']
             and reader.get('arithmetic_packets_verified') == plan['arithmetic_packets']
             and reader.get('anchors_verified') == plan['original_anchors']
             and producer.get('events_self_checked') == plan['events']
             and producer.get('producer_rpc_bytes') == reader['proof_bytes'],
             'complete event anchor or stream-byte census disagreement')


def _run(vault, output_path, pins, control):
    from .private_output import PrivateOutput
    from .private_registration import REQUIRED_TRAINING_POLICY
    from .private_pipe_verifier import training_expected
    from .private_runner import record_private_training
    import jax
    import numpy as np

    started_utc, started_epoch, started_mono = _utc(), time.time_ns(), time.monotonic_ns()
    holder = {}
    binaries = pins['binaries']

    def full_callback(owner, recorder, run, trainer, output):
        try:
            _recheck(pins)
            expected = training_expected(recorder.proof_expected())
            output.write_json('full-training-expected.public.json', expected)
            _check_openings(owner.opening_status(), unopened=True)
            _status(control, 'checking-recorded-numerical-relation', started_utc=started_utc)
            numerical = _child_json([
                binaries['deepseek_private_training_check']['path'],
                str(output.prover_path() / 'full-training-expected.public.json'),
                str(output.prover_path() / 'original-root-messages.private.json')], timeout=900)
            _require(numerical.get('schema') == 'tiny792-private126-bound-numerical-result-v1'
                     and numerical.get('numerical', {}).get('different_words') == 0
                     and numerical.get('whole_training_verified') is False,
                     'recorded numerical relation refused')
            output.write_json('full-numerical-check.private.json', numerical)
            plan = _child_json([
                binaries['deepseek_private_training_verify']['path'],
                str(output.prover_path() / 'full-training-expected.public.json'), '--plan'], timeout=300)
            _check_plan(plan)
            output.write_json('full-proof-plan.public.json', plan)
            descriptors = list(run.registration['objects'].values())
            for record in run.records:
                descriptors.extend((*record['outgoing_objects'].values(), record['batch'], record['trace']))
            originals = owner.original_handles(descriptors)
            _require(len(originals) == 43 and len({x['root'] for x in originals}) == 43,
                     'all original owner handles required')
            started = recorder.start_training_verification()
            output.write_json('full-reader-start.public.json', started)
            _status(control, 'generating-and-independently-verifying-full-proof',
                    started_utc=started_utc, expected_events=plan['events'],
                    expected_arithmetic_packets=plan['arithmetic_packets'])
            producer = owner.prove({'operation': 'prove_private_training', 'expected': expected,
                                    'originals': originals, 'event_limit': None})
            output.write_json('full-producer-summary.private.json', producer)
            _status(control, 'awaiting-independent-final-verdict', started_utc=started_utc)
            reader = recorder.finish_training_verification()
            output.write_json('full-reader-summary.private.json', reader)
            _check_receipts(reader, producer, started, plan)
            openings = owner.opening_status()
            _check_openings(openings)
            output.write_json('full-original-opening-status.private.json', openings)
            holder.update(reader=reader, producer=producer, openings=openings)
            return {'scope': 'actual-complete-proof-and-independent-verification',
                    'producer': producer, 'independent_reader': reader, 'original_openings': openings}
        except BaseException:
            traceback.print_exc()
            raise

    _status(control, 'fresh-registration-and-two-step-training', started_utc=started_utc)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('data',),
                            axis_types=(jax.sharding.AxisType.Explicit,))
    with jax.set_mesh(mesh):
        recording = record_private_training(vault, output_path / 'private-output',
            ozaki_binary=binaries['deepseek_ozaki_server']['path'],
            ozaki_sha256=binaries['deepseek_ozaki_server']['sha256'],
            pcs_binary=binaries['deepseek_private_trace_pcs']['path'],
            pcs_sha256=binaries['deepseek_private_trace_pcs']['sha256'],
            recorder_source_sha256=pins['recorder_source_sha256'], environment=dict(os.environ),
            training_policy=REQUIRED_TRAINING_POLICY,
            training_verifier=binaries['deepseek_private_training_verify']['path'],
            training_verifier_sha256=binaries['deepseek_private_training_verify']['sha256'],
            after_recording=full_callback)
    _require(holder.get('reader', {}).get('whole_chain_verified') is True,
             'complete independent Reader receipt missing')
    reader, producer = holder['reader'], holder['producer']
    summary = {'schema': 'tiny792-private-full-quickstart-result-v1',
        'relation_id': RELATION_ID, 'whole_training_verified': True, 'whole_chain_verified': True,
        'independently_verified': True, 'physical_EOF_verified': True,
        'recorded_steps': 2, 'recorder_journal_replayed': True,
        'all_trace_verified': False, 'raw_code_and_i64_capture_bridge_verified': False,
        'seed_to_w0_verified': False, 'end_to_end_zero_knowledge_claim': False,
        'proof_bytes': reader['proof_bytes'], 'events_verified': reader['events_verified'],
        'arithmetic_packets_verified': reader['arithmetic_packets_verified'],
        'anchors_verified': reader['anchors_verified'], 'required_components': 126,
        'proof_archive_retained': False}
    control.write_json('result.private.json', summary)
    _status(control, 'complete', **summary, started_utc=started_utc, finished_utc=_utc(),
            calendar_elapsed_ns=time.time_ns() - started_epoch,
            monotonic_elapsed_ns=time.monotonic_ns() - started_mono,
            producer_combined_ns=producer['producer_ns'], recording_status=recording)
    return summary


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self, _message):
            raise QuickstartError('command arguments rejected')
    parser = Parser(description=__doc__)
    parser.add_argument('--vault', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bin-dir', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    try:
        args = parser.parse_args(argv)
    except QuickstartError:
        print('CPU full quickstart arguments refused.', file=sys.stderr)
        return 2
    try:
        vault, output, binary_dir = _paths(args)
        if args.preflight:
            with _redirect_diagnostics():
                _inspect(vault, binary_dir)
            print('CPU full-proof preflight passed. No training or proof ran.')
            return 0
        os.umask(0o077)
        bundle_fd = _new_bundle(output)
        try:
            from .private_output import PrivateOutput
            with PrivateOutput(output / 'control') as control:
                with _redirect_diagnostics(control.prover_path() / 'diagnostics.private.log'):
                    try:
                        _status(control, 'checking-pinned-setup')
                        pins = _inspect(vault, binary_dir)
                        control.write_json('run-pins.private.json', pins)
                        _run(vault, output, pins, control)
                    except BaseException:
                        traceback.print_exc()
                        _status(control, 'failed', finished_utc=_utc())
                        raise
        finally:
            os.close(bundle_fd)
    except BaseException:
        if 'args' in locals() and args.preflight:
            print('CPU full-proof preflight refused. Check the pinned setup, vault and binaries.', file=sys.stderr)
        else:
            print('Full CPU proof run refused; private diagnostics retained if the bundle was created.',
                  file=sys.stderr)
        return 1
    print('Complete private CPU training proof independently verified.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
