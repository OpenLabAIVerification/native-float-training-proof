"""Enforce the unchanged Marin/runtime pins and record the new CPU implementation."""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
import pathlib
from ..tiny_transformer import reference_profile
from .callback_fp import POLICY_ID, environment_snapshot, gradual_rne
BASELINE_REFERENCE_SHA256='9d0a95d8745d6f979c4f9825fca8f6ca5cdcca0007853b360ee4f55e0ce3a6b9'

def _hash(path):
    h=hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()

def verify_reference():
    required={'JAX_PLATFORMS':'cpu','JAX_ENABLE_X64':'false',
              'XLA_FLAGS':'--xla_cpu_multi_thread_eigen=false --xla_force_host_platform_device_count=1',
              'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4',
              'VECLIB_MAXIMUM_THREADS':'4','RAYON_NUM_THREADS':'4'}
    for name,value in required.items():
        if os.environ.get(name)!=value:
            raise ValueError('pinned CPU environment changed: '+name)
    baseline_path=pathlib.Path(reference_profile.__file__).with_name('CPU_REFERENCE.json')
    if _hash(baseline_path)!=BASELINE_REFERENCE_SHA256:
        raise ValueError('approved baseline reference changed')
    baseline=json.loads(baseline_path.read_text())
    source=pathlib.Path(next(iter(importlib.util.find_spec('haliax').submodule_search_locations))).parents[3]
    dependencies=pathlib.Path(next(iter(importlib.util.find_spec('finestore').submodule_search_locations))).parents[3]
    observed=reference_profile.collect(source,dependencies,{})
    keys=('marin_commit','source_sha256','numerical_runtime_sha256','numerical_package_versions','installed_package_versions','harness_sha256')
    for key in keys:
        if observed[key]!=baseline[key]:
            raise ValueError('pinned Marin/runtime identity changed: '+key)
    with gradual_rne():
        callback_mode=environment_snapshot()
    local=pathlib.Path(__file__).parent
    implementation={p.name:_hash(p) for p in sorted(local.glob('*.py')) if not p.name.startswith('tests_')}
    return {'baseline_reference_sha256':_hash(baseline_path),'marin_commit':observed['marin_commit'],
            'unchanged_source_files':len(observed['source_sha256']),
            'unchanged_runtime_files':len(observed['numerical_runtime_sha256']),
            'numerical_package_versions':observed['numerical_package_versions'],
            'environment':required,
            'callback_arithmetic_policy':{'id':POLICY_ID,'mode':callback_mode,
                'scope':'host-callbacks-only;native-XLA-kernels-unchanged'},
            'implementation_sha256':implementation}
