"""Actual two-update compiled CPU capture, with registration hooks.

The default numerical mode never labels captures as cryptographic evidence.
The registered mode additionally requires independent pretraining receipts;
complete-training acceptance remains owned by the arithmetic verifier.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import pathlib
import time
import equinox as eqx
import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from ..tiny_transformer import reference as original
from .backend import OzakiServer
from .dataset import PUBLIC_DATA_DIR
from .dataset_s8 import load_public_dataset,initial_cursor,make_batch,verify_batch
from .reference import build_model,build_step,example,parameter_layout
from .provenance import verify_reference
from . import PROFILE_ID

def tensor(value,dtype,layout=None):
    a=np.asarray(jax.device_get(value))
    if dtype=='bf16': a=a.astype(np.float32)
    if a.dtype.itemsize!=4: raise ValueError('expected expanded4-byte words')
    row={'dtype':dtype,'shape':list(a.shape),'words_hex':[f'{int(x):08x}' for x in a.reshape(-1).view(np.uint32)]}
    if layout is not None: row['layout']=layout
    return row

def private_json(path,value):
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w') as f:
        json.dump(value,f,indent=2,sort_keys=True);f.write('\n')
        f.flush();os.fsync(f.fileno())

class CPUTrainer:
    def __init__(self,binary,dataset,output):
        if jax.default_backend()!='cpu' or jax.config.jax_enable_x64:
            raise ValueError('CPU/x64-disabled profile required')
        self.provenance=verify_reference()
        self.server=OzakiServer(binary)
        self.dataset=dataset
        self.output=pathlib.Path(output)
        self.model=build_model(self.server)
        self.step_function,self.layout=build_step(self.model)
        self.m=jnp.zeros(792,dtype=jnp.float32);self.v=jnp.zeros(792,dtype=jnp.float32)
        self.counters=jnp.zeros(3,dtype=jnp.int32)
        self.key=jax.random.PRNGKey(original.TRAINING_SEED)
        self.lr=jnp.float32(.0006)
        self.loader=initial_cursor(dataset)
        self.compiled=None
        self.captures=[]

    def snapshot(self):
        flat=jnp.concatenate([a.reshape(-1) for a in jax.tree_util.tree_leaves(self.model)])
        return {'masters':tensor(flat,'f32',self.layout),'m':tensor(self.m,'f32',self.layout),
                'v':tensor(self.v,'f32',self.layout),'counters':tensor(self.counters,'i32'),
                'lr':tensor(jnp.reshape(self.lr,(1,)),'f32'),'rng':tensor(self.key,'u32'),
                'loader':self.loader}

    def train_step(self,incoming,batch_payload):
        if incoming!=self.snapshot():
            raise ValueError('training input differs from retained registered state')
        batch=verify_batch(self.dataset,batch_payload,self.loader)
        args=(self.model,self.m,self.v,self.counters,example(list(batch.tokens)),self.key,self.lr)
        if self.compiled is None:
            start=time.perf_counter()
            lowered=eqx.filter_jit(self.step_function).lower(*args)
            self.compiled=lowered.compile()
            self.compile_seconds=time.perf_counter()-start
            (self.output/'optimized_hlo.txt').write_text(self.compiled.compiled.as_text())
        call_start=self.server.calls
        projection_start=len(self.server.projection_events)
        start=time.perf_counter()
        result=jax.block_until_ready(self.compiled(*args))
        elapsed=time.perf_counter()-start
        loss,g,new_model,nm,nv,nc,updates,key,norm,clipped=result
        if np.asarray(nm).dtype!=np.dtype(np.float32) or np.asarray(nv).dtype!=np.dtype(np.float32):
            raise ValueError('moments are not physically FP32 arrays')
        self.model,self.m,self.v,self.counters,self.key=new_model,nm,nv,nc,key
        self.loader=batch.cursor_after
        outgoing=self.snapshot()
        capture={'step':batch.index+1,'batch':batch.to_payload(),'incoming':incoming,'outgoing':outgoing,
                 'loss':tensor(loss,'f32'),'gradients':tensor(g,'f32',self.layout),
                 'updates':tensor(updates,'f32',self.layout),'norm':tensor(norm,'f32'),
                 'clipped_gradients':tensor(clipped,'f32',self.layout),'seconds':elapsed,
                 'ozaki_calls':self.server.calls-call_start,
                 'ozaki_trace':self.server.trace[call_start:self.server.calls]}
        capture['projection_components']=self.server.projection_events[projection_start:]
        # Rematerialization can repeat forward GEMMs; the seven projections
        # still require forward,dX,dW, for at least21 actual backend calls.
        if capture['ozaki_calls']<21:
            raise ValueError(f"expected at least21 actual Ozaki GEMMs, got{capture['ozaki_calls']}")
        self.captures.append(capture)
        private_json(self.output/f'private-step-{batch.index+1}.json',capture)
        return outgoing

    def close(self): self.server.close()

def run_numeric(args):
    output=pathlib.Path(args.output)
    output.mkdir(parents=True,exist_ok=False,mode=0o700)
    dataset=load_public_dataset(args.data_dir,source_shard=args.shard)
    trainer=CPUTrainer(args.ozaki_server,dataset,output)
    try:
        before=trainer.snapshot()
        private_json(output/'private-initial.json',before)
        for _ in range(2):
            batch=make_batch(dataset,before['loader'])
            before=trainer.train_step(before,batch.to_payload())
        report={'profile_id':PROFILE_ID,'scope':'actual compiled CPU numerical capture; no complete-training proof',
                'parameters':792,'steps':2,'dataset_root':dataset.dataset_root,'source_membership':dataset.source_membership,
                'compile_seconds':trainer.compile_seconds,'ozaki_calls':trainer.server.calls,
                'ozaki_server_sha256':trainer.server.binary_sha256,
                'provenance':trainer.provenance,
                'loss_words':[x['loss']['words_hex'][0] for x in trainer.captures],
                'step_seconds':[x['seconds'] for x in trainer.captures],
                'state_handoff':trainer.captures[0]['outgoing']==trainer.captures[1]['incoming'],
                'complete_training_proof_verified':False}
        (output/'RESULT.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
        print(json.dumps(report,sort_keys=True))
        return report
    finally: trainer.close()

def run_registered_rehearsal(args):
    """Exercise ordering with real training and hiding roots; never accept a claim.

    This is a deliberately disposable integration rehearsal. The live PCS owner
    is closed on return. A later complete-proof target must register fresh roots
    and consume their original owners before closing them.
    """
    from .registration import NativePCSClient,build_registration,digest
    from .verifier import RegistryProcessClient,execute_registered_training,VerificationError
    output=pathlib.Path(args.output)
    output.mkdir(parents=True,exist_ok=False,mode=0o700)
    dataset=load_public_dataset(args.data_dir,source_shard=args.shard)
    profile_path=pathlib.Path(args.recipe)
    recipe=json.loads(profile_path.read_text())
    if recipe.get('profile_id')!=PROFILE_ID:
        raise ValueError('wrong CPU recipe identity')
    trainer=CPUTrainer(args.ozaki_server,dataset,output)
    if recipe.get('cpu_implementation_sha256')!=trainer.provenance['implementation_sha256']:
        trainer.close()
        raise ValueError('registered CPU implementation hashes differ')
    if recipe.get('ozaki_binary_sha256')!=trainer.server.binary_sha256 or recipe.get('pcs_binary_sha256')!=args.pcs_sha256:
        trainer.close()
        raise ValueError('registered CPU/PCS binary hashes differ')
    source_dir=args.data_dir or str(PUBLIC_DATA_DIR)
    try:
        initial=trainer.snapshot()
        private_json(output/'private-initial.json',initial)
        with NativePCSClient(args.pcs_server,args.pcs_sha256) as commitments:
            private=commitments.commit_state(initial)
            registration=build_registration(os.urandom(32).hex(),recipe,dataset.to_payload(),initial,private_commitments=private)
            with RegistryProcessClient(recipe_path=profile_path,data_dir=source_dir,source_shard=args.shard,
                                       journal_path=output/'notary.journal',expected_source_hashes={
                                           n:recipe['cpu_implementation_sha256'][n]
                                           for n in ('registration.py','verifier.py','proof_journal.py','dataset_s8.py','dataset.py')}) as verifier:
                def callback(state,batch):
                    outgoing=trainer.train_step(state,batch)
                    c=trainer.captures[-1]
                    return outgoing,{'step':c['step'],'loss_word':c['loss']['words_hex'][0],
                                     'ozaki_calls':c['ozaki_calls']}
                result=execute_registered_training(verifier,registration,callback,initial_state=initial,commitments=commitments)
                try:
                    verifier.finish_training()
                except VerificationError as e:
                    refusal=str(e)
                else:
                    raise ValueError('incomplete arithmetic relation incorrectly accepted training')
        report={'profile_id':recipe['profile_id'],'scope':'registered two-step CPU integration rehearsal; no complete-training proof',
                'parameters':792,'steps':2,'registration_digest':digest(registration),
                'initial_objects':registration['object_count'],'new_objects_per_step':[r['new_object_count'] for r in result['records']],
                'dataset_root':dataset.dataset_root,'source_membership':dataset.source_membership,
                'receipts':result['receipts'],'loss_words':[c['loss']['words_hex'][0] for c in trainer.captures],
                'ozaki_calls':trainer.server.calls,'ozaki_server_sha256':trainer.server.binary_sha256,
                'pcs_server_sha256':args.pcs_sha256,'compile_seconds':trainer.compile_seconds,
                'provenance':trainer.provenance,
                'step_seconds':[c['seconds'] for c in trainer.captures],
                'state_handoff':trainer.captures[0]['outgoing']==trainer.captures[1]['incoming'],
                'complete_training_proof_verified':False,'expected_final_refusal':refusal,
                'native_owner_closed':True,'can_resume_this_proof_attempt':False}
        (output/'REGISTRATION.json').write_text(json.dumps(registration,indent=2,sort_keys=True)+'\n')
        (output/'STEP_RECORDS.json').write_text(json.dumps(result['records'],indent=2,sort_keys=True)+'\n')
        (output/'RESULT.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
        print(json.dumps(report,sort_keys=True))
        return report
    finally:
        trainer.close()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True);p.add_argument('--shard',required=True)
    p.add_argument('--data-dir');p.add_argument('--ozaki-server',required=True)
    p.add_argument('--registered-rehearsal',action='store_true')
    p.add_argument('--recipe');p.add_argument('--pcs-server');p.add_argument('--pcs-sha256')
    args=p.parse_args()
    mesh=jax.sharding.Mesh(np.asarray(jax.devices()),('data',),axis_types=(jax.sharding.AxisType.Explicit,))
    with jax.set_mesh(mesh):
        if args.registered_rehearsal:
            if not all((args.recipe,args.pcs_server,args.pcs_sha256)):
                p.error('registered rehearsal requires --recipe --pcs-server --pcs-sha256')
            run_registered_rehearsal(args)
        else:
            run_numeric(args)

if __name__=='__main__': main()
