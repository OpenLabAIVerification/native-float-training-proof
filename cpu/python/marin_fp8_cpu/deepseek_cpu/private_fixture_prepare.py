"""Prepare prover-only inputs without registering, training, or proving.

Run with the pinned CPU environment. The source configuration, vault and all
fixture content stay private. Standard output is a fixed preparation notice;
there is deliberately no public per-run manifest or private-value export flag.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import stat
import sys

from .private_contract import public_contract, public_preparation_status


def _private_source_config(path):
    """Read only an owned, non-symlink, owner-only private configuration."""
    target=Path(path)
    if not target.is_absolute() or any(p.is_symlink() for p in (target,*target.parents)):
        raise ValueError('private configuration path')
    if any((p/'.git').exists() or (p/'.git').is_symlink() for p in target.parents):
        raise ValueError('private configuration must stay outside Git')
    flags=os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_NONBLOCK',0)
    descriptor=os.open(target,flags)
    try:
        info=os.fstat(descriptor)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid()
                or stat.S_IMODE(info.st_mode)&0o077 or info.st_nlink!=1 or info.st_size>16384):
            raise ValueError('private configuration permissions or size')
        with os.fdopen(descriptor,'rb',closefd=False) as stream:
            raw=stream.read(16385)
    finally:
        os.close(descriptor)
    if len(raw)>16384:
        raise ValueError('private configuration byte bound')
    def pairs(items):
        result={}
        for key,value in items:
            if key in result: raise ValueError('private configuration fields')
            result[key]=value
        return result
    def bad_number(_):
        raise ValueError('private configuration number')
    try:
        value=json.loads(raw,object_pairs_hook=pairs,parse_float=bad_number,parse_constant=bad_number)
        keys={'source_shard','expected_source_sha256','expected_decoded_sha256','source_metadata','excluded_source_rows'}
        if type(value)is not dict or set(value)!=keys:
            raise ValueError('private configuration fields')
        if type(value['source_shard'])is not str or not Path(value['source_shard']).is_absolute():
            raise ValueError('private source path')
        for name in ('expected_source_sha256','expected_decoded_sha256'):
            word=value[name]
            if type(word)is not str or len(word)!=64 or any(c not in '0123456789abcdef'for c in word):
                raise ValueError('private source identity')
        rows=value['excluded_source_rows']
        if type(rows)is not list or any(type(i)is not int or i<0 for i in rows) or len(rows)>1024:
            raise ValueError('private selection exclusions')
        meta=value['source_metadata']
        if (type(meta)is not dict or set(meta)!={'repository','revision','shard'}
                or any(type(v)is not str or not 1<=len(v)<=512 for v in meta.values())):
            raise ValueError('private source provenance')
    except (ValueError,TypeError,UnicodeError,RecursionError):
        raise ValueError('invalid private source configuration') from None
    return value


def _reference_template():
    # No live Ozaki service is needed: constructing/tracing a model does not
    # execute its callbacks. Numerical functions remain the existing reference.
    from .provenance import verify_reference
    from .reference import build_model,parameter_layout
    verify_reference()
    model=build_model(object())
    _,_,layout=parameter_layout(model)
    return model,layout


def check_fixture_reference(vault,*,compile_only=False):
    """Check initial inputs against the unchanged reference; no update executes."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import numpy as np
    # Private preparation never writes a persistent shared compilation cache.
    jax.config.update('jax_enable_compilation_cache',False)
    from .private_fixture import load_private_fixture,hydrate_model
    from .reference import build_step,example,parameter_layout
    fixture=load_private_fixture(vault)
    template,layout=_reference_template()
    model=hydrate_model(template,fixture)
    _,_,actual_layout=parameter_layout(model)
    if actual_layout!=layout:
        raise ValueError('private input architecture mismatch')
    payload=fixture.private_payload()
    state=payload['initial_state']
    def tensor(name,dtype):
        item=state[name]
        raw=np.asarray([int(x,16)for x in item['words_hex']],dtype=np.uint32)
        return jnp.asarray(raw.view(dtype).reshape(item['shape']))
    args=(model,tensor('m',np.float32),tensor('v',np.float32),tensor('counters',np.int32),
          example(payload['batches'][0]['tokens']),tensor('rng',np.uint32),
          jnp.reshape(tensor('lr',np.float32),()))
    if compile_only:
        step,_=build_step(model)
        lowered=eqx.filter_jit(step).lower(*args)
        # Compilation does not execute a training update or the host callbacks.
        lowered.compile()
    return public_preparation_status()


def main(argv=None):
    class PrivateParser(argparse.ArgumentParser):
        def error(self,_message):
            raise ValueError('private command arguments')
    parser=PrivateParser(description=__doc__)
    parser.add_argument('mode',choices=('contract','prepare','check'))
    parser.add_argument('--vault')
    parser.add_argument('--private-source-config')
    parser.add_argument('--compile-only',action='store_true')
    try:
        args=parser.parse_args(argv)
        if args.mode=='contract':
            if args.vault or args.private_source_config or args.compile_only:
                raise ValueError('contract takes no private arguments')
            result=public_contract()
        else:
            if not args.vault:
                raise ValueError('prover-only vault required')
            if args.mode=='prepare' and (not args.private_source_config or args.compile_only):
                raise ValueError('preparation configuration required')
            if args.mode=='check' and args.private_source_config:
                raise ValueError('checking takes no source configuration')
            import jax
            import numpy as np
            jax.config.update('jax_enable_compilation_cache',False)
            mesh=jax.sharding.Mesh(np.asarray(jax.devices()),('data',),axis_types=(jax.sharding.AxisType.Explicit,))
            with jax.set_mesh(mesh):
                if args.mode=='prepare':
                    from .private_fixture import create_private_fixture
                    cfg=_private_source_config(args.private_source_config)
                    _,layout=_reference_template()
                    result=create_private_fixture(args.vault,cfg.pop('source_shard'),layout=layout,**cfg)
                else:
                    result=check_fixture_reference(args.vault,compile_only=args.compile_only)
        sys.stdout.write(json.dumps(result,sort_keys=True,separators=(',',':'))+'\n')
        return 0
    except Exception:
        # Parser/configuration/fixture failures must never echo private JSON,
        # paths, witness values, hashes, tokens, exception chains or tracebacks.
        sys.stderr.write('Private fixture preparation/check refused.\n')
        return 2


if __name__=='__main__':
    raise SystemExit(main())
