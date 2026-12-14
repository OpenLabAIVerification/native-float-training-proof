"""Opt-in, same-step trace commitments with an unchanged compiled CPU step.

Private traces are prepared and committed before the next recorded training step.
A bounded after-training proof callback runs while the ORIGINAL owners are live.
The command-line pilot never starts a complete-training proof. Complete
acceptance requires the independently pinned full-stream verifier and bytes.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import pathlib
import time
import jax
import numpy as np
from . import PROFILE_ID
from .runner import CPUTrainer, private_json
from .reference import example
from .dataset import PUBLIC_DATA_DIR
from .dataset_s8 import load_public_dataset, make_batch
from .registration import (NativePCSClient, build_registration, training_stream_policy,
                           TRAINING_STREAM_BYTES, TRAINING_STREAM_EVENTS)
from .verifier import RegistryProcessClient, execute_registered_training, VerificationError
from .trace_capture import TracePlan
from .trace_commitment import make_trace_policy

def _requested_training_policy(args):
    executable=getattr(args,'training_stream_verifier',None)
    sha256=getattr(args,'training_stream_sha256',None)
    if bool(executable)!=bool(sha256):
        raise ValueError('training stream verifier requires executable and hash')
    if executable is None:
        return None
    if hashlib.sha256(pathlib.Path(executable).read_bytes()).hexdigest()!=sha256:
        raise ValueError('training stream verifier binary hash differs')
    policy={'schema':'deepseek-required-training-stream-policy-v1',
            'factory':'deepseek-fixed119-s8-two-step-v1','verifier_sha256':sha256,
            'max_total_bytes':TRAINING_STREAM_BYTES,'max_events':TRAINING_STREAM_EVENTS}
    return training_stream_policy({'trace_protocol':{},'training_bundle':policy})

def _array(payload):
    kinds={'f32':np.float32,'u32':np.uint32,'i32':np.int32}
    if payload['dtype'] not in kinds: raise ValueError('unsupported endpoint encoding')
    return np.asarray([int(x,16) for x in payload['words_hex']],dtype=np.uint32).view(kinds[payload['dtype']]).reshape(payload['shape'])

def _arguments(trainer,batch):
    return (trainer.model,trainer.m,trainer.v,trainer.counters,example(list(batch.tokens)),trainer.key,trainer.lr)

def _baseline_result(trainer,capture):
    return (_array(capture['loss']),_array(capture['gradients']),trainer.model,trainer.m,trainer.v,
            trainer.counters,_array(capture['updates']),trainer.key,_array(capture['norm']),_array(capture['clipped_gradients']))

def _load(args):
    if jax.config.jax_default_prng_impl!='threefry2x32' or not jax.config.jax_threefry_partitionable:
        raise ValueError('registered raw RNG policy requires partitionable Threefry2x32')
    data=load_public_dataset(args.data_dir,source_shard=args.shard)
    trainer=CPUTrainer(args.ozaki_server,data,args.output)
    try:
        batch=make_batch(data,trainer.loader)
        plan=TracePlan.build(trainer.step_function,*_arguments(trainer,batch),server=trainer.server)
        return data,trainer,plan
    except BaseException:
        trainer.close()
        raise

def prepare_profile(args):
    # Structural JAX tracing only: no update, commitment, proof or private export.
    training_policy=_requested_training_policy(args)
    data,trainer,plan=_load(args)
    try:
        recipe=json.loads(pathlib.Path(args.base_recipe).read_text())
        if recipe['profile_id']!=PROFILE_ID: raise ValueError('wrong numerical recipe')
        recipe['cpu_implementation_sha256']=trainer.provenance['implementation_sha256']
        recipe['ozaki_binary_sha256']=trainer.server.binary_sha256
        recipe['pcs_binary_sha256']=args.pcs_sha256
        recipe['trace_protocol']=make_trace_policy(plan.layout)
        recipe['new_object_roots_per_step']=8
        recipe['initialization']['master_input_statement']='registered-finite-fp32-W0'
        recipe['initialization']['model_seed_role']='provenance-only; not a proved seed-to-W0 predicate'
        if training_policy is not None:
            recipe['training_bundle']=training_policy
        elif 'training_bundle' in recipe:
            raise ValueError('base recipe full-stream policy requires its explicitly pinned verifier')
        if args.trace_packet_sha256: recipe['trace_packet_verifier_sha256']=args.trace_packet_sha256
        if args.native_kernel_sha256:
            recipe['native_kernel_verifier_sha256']=args.native_kernel_sha256
            recipe['native_kernel_cases']=['input-rms-forward-row0-v1']
        out=pathlib.Path(args.recipe_output)
        with out.open('x') as f:
            json.dump(recipe,f,indent=2,sort_keys=True);f.write('\n')
        return {'profile':str(out),'numerical_profile_id':PROFILE_ID,'trace_words':recipe['trace_protocol']['logical_words'],
                'trace_pages':recipe['trace_protocol']['page_count'],'training_steps_executed':0,'full_chain_run':False}
    finally: trainer.close()

def run_registered_trace(args,after_training=None):
    training_policy=_requested_training_policy(args)
    output=pathlib.Path(args.output)
    output.mkdir(parents=True,exist_ok=False,mode=0o700)
    data,trainer,plan=_load(args)
    try:
        recipe=json.loads(pathlib.Path(args.recipe).read_text())
        if recipe.get('profile_id')!=PROFILE_ID: raise ValueError('wrong numerical recipe')
        if recipe.get('trace_protocol')!=make_trace_policy(plan.layout): raise ValueError('unapproved trace layout')
        if training_stream_policy(recipe)!=training_policy:
            raise ValueError('unapproved training stream verifier policy')
        if args.trace_packet_sha256 and recipe.get('trace_packet_verifier_sha256')!=args.trace_packet_sha256:
            raise ValueError('unapproved trace packet verifier')
        if args.native_kernel_sha256 and recipe.get('native_kernel_verifier_sha256')!=args.native_kernel_sha256:
            raise ValueError('unapproved native kernel verifier')
        if recipe.get('cpu_implementation_sha256')!=trainer.provenance['implementation_sha256']:
            raise ValueError('registered trace implementation hashes differ')
        if recipe.get('ozaki_binary_sha256')!=trainer.server.binary_sha256 or recipe.get('pcs_binary_sha256')!=args.pcs_sha256:
            raise ValueError('registered binary hashes differ')
        initial=trainer.snapshot();private_json(output/'private-initial.json',initial)
        elapsed=[];traces=[]
        with NativePCSClient(args.pcs_server,args.pcs_sha256) as commitments:
            private=commitments.commit_state(initial)
            registration=build_registration(os.urandom(32).hex(),recipe,data.to_payload(),initial,private_commitments=private)
            names=('registration.py','verifier.py','proof_journal.py','dataset_s8.py','dataset.py','trace_commitment.py','trace_capture.py')
            with RegistryProcessClient(recipe_path=args.recipe,data_dir=args.data_dir or str(PUBLIC_DATA_DIR),source_shard=args.shard,
                    journal_path=output/'notary.journal',expected_source_hashes={n:recipe['cpu_implementation_sha256'][n] for n in names},
                    trace_packet_verifier=args.trace_packet_verifier,trace_packet_sha256=args.trace_packet_sha256,
                    native_kernel_verifier=args.native_kernel_verifier,native_kernel_sha256=args.native_kernel_sha256,
                    training_stream_verifier=getattr(args,'training_stream_verifier',None),
                    training_stream_sha256=getattr(args,'training_stream_sha256',None)) as verifier:
                def callback(state,batch_payload):
                    batch=make_batch(data,trainer.loader)
                    if batch.to_payload()!=batch_payload: raise ValueError('trace batch differs from recorded batch')
                    original_args=_arguments(trainer,batch)
                    outgoing=trainer.train_step(state,batch_payload)
                    capture=trainer.captures[-1]
                    start=time.perf_counter()
                    replay=plan.capture(original_args,_baseline_result(trainer,capture))
                    trace=replay.to_payload()
                    elapsed.append(time.perf_counter()-start);traces.append(trace)
                    private_json(output/f'private-trace-{batch.index+1}.json',trace)
                    return outgoing,trace
                result=execute_registered_training(verifier,registration,callback,initial_state=initial,
                            commitments=commitments,trace_builder=lambda capture:capture)
                # Deferred proofs may begin only after BOTH independently recorded steps.
                deferred=after_training(commitments,registration,result,traces,trainer,verifier) if after_training else None
                try: final=verifier.finish_training()
                except VerificationError as error: final=None;refusal=str(error)
                else:
                    refusal=None
                    if training_policy is None or final.get('declared_training_relation_verified') is not True:
                        raise ValueError('unverified complete-training statement was accepted')
                complete=final is not None
                report={'schema':'deepseek-committed-trace-targeted-run-v1','profile_id':PROFILE_ID,
                    'scope':('complete declared two-step training relation' if complete else
                             'two-step recording and optional bounded deferred proof; no complete-chain proof'),
                    'parameters':792,'steps':2,'sequence':8,'initial_objects':registration['object_count'],
                    'new_objects_per_step':[x['new_object_count'] for x in result['records']],
                    'trace_logical_words':recipe['trace_protocol']['logical_words'],'trace_pages_per_step':recipe['trace_protocol']['page_count'],
                    'capture_mode':recipe['trace_protocol']['capture_mode'],'trace_seconds':elapsed,
                    'loss_words':[c['loss']['words_hex'][0] for c in trainer.captures],
                    'state_handoff':trainer.captures[0]['outgoing']==trainer.captures[1]['incoming'],
                    'trace_receipts_before_next_step':True,'deferred_proof_result':deferred,
                    'complete_training_proof_verified':complete,'full_chain_run':complete,'expected_final_refusal':refusal,
                    'training_verification':final,
                    'original_owner_live_during_deferred_callback':True,'receipts':result['receipts'],
                    'provenance':trainer.provenance}
                for name,payload in [('REGISTRATION.json',registration),('STEP_RECORDS.json',result['records']),('RESULT.json',report)]:
                    (output/name).write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
                return report
    finally: trainer.close()

def bounded_deferred_pilot(owner,registration,result,traces,trainer,verifier):
    """Selected genuine components after training; never complete-step acceptance."""
    before=owner.opening_status()
    results=[]
    (trainer.output/'bounded-proofs').mkdir(mode=0o700)
    for kind in ('master-bf16-cast-v1','trace-exact-e4-dot-v1'):
        path=trainer.output/'bounded-proofs'/kind
        count=8  # Cast words, or contraction K for the single dot output.
        start=time.perf_counter()
        produced=owner.prove_trace_packet(registration,result['records'][0],packet_kind=kind,
                    output_directory=path,projection=0,count=count)
        generation=time.perf_counter()-start
        start=time.perf_counter()
        verified=verifier.verify_trace_packet(1,kind,str(path/'proof.bin'),projection=0,count=count)
        checking=time.perf_counter()-start
        results.append({'packet_kind':kind,'producer_seconds':generation,'independent_check_seconds':checking,
                        'producer':produced,'verifier':verified})
    for kernel_id in registration['objects']['recipe']['profile'].get('native_kernel_cases',[]):
        path=trainer.output/'bounded-proofs'/kernel_id
        start=time.perf_counter()
        produced=owner.prove_native_kernel(registration,result['records'][0],kernel_id=kernel_id,output_directory=path)
        generation=time.perf_counter()-start
        start=time.perf_counter()
        verified=verifier.verify_native_kernel(1,kernel_id,str(path/'proof.bin'))
        checking=time.perf_counter()-start
        results.append({'kernel_id':kernel_id,'producer_seconds':generation,'independent_check_seconds':checking,
                        'producer':produced,'verifier':verified})
    return {'scope':'selected bounded components against original registered roots after both step receipts',
            'complete_training_proof':False,'opening_status_before':before,'packets':results,
            'opening_status_after':owner.opening_status()}

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--shard',required=True)
    p.add_argument('--data-dir');p.add_argument('--ozaki-server',required=True);p.add_argument('--pcs-server',required=True)
    p.add_argument('--pcs-sha256',required=True);p.add_argument('--recipe');p.add_argument('--base-recipe');p.add_argument('--recipe-output')
    p.add_argument('--trace-packet-verifier');p.add_argument('--trace-packet-sha256');p.add_argument('--targeted-deferred-pilot',action='store_true')
    p.add_argument('--native-kernel-verifier');p.add_argument('--native-kernel-sha256')
    p.add_argument('--training-stream-verifier');p.add_argument('--training-stream-sha256')
    args=p.parse_args()
    if bool(args.trace_packet_verifier)!=bool(args.trace_packet_sha256): p.error('trace verifier requires executable and hash')
    if bool(args.native_kernel_verifier)!=bool(args.native_kernel_sha256): p.error('native kernel verifier requires executable and hash')
    if bool(args.training_stream_verifier)!=bool(args.training_stream_sha256): p.error('training stream verifier requires executable and hash')
    if args.targeted_deferred_pilot and not args.trace_packet_verifier: p.error('deferred pilot requires pinned trace verifier')
    if bool(args.base_recipe)!=bool(args.recipe_output): p.error('profile preparation needs both recipe paths')
    if not args.base_recipe and not args.recipe: p.error('run needs an approved recipe')
    mesh=jax.sharding.Mesh(np.asarray(jax.devices()),('data',),axis_types=(jax.sharding.AxisType.Explicit,))
    with jax.set_mesh(mesh):
        callback=bounded_deferred_pilot if args.targeted_deferred_pilot else None
        report=prepare_profile(args) if args.base_recipe else run_registered_trace(args,callback)
    print(json.dumps(report,sort_keys=True))

if __name__=='__main__': main()
