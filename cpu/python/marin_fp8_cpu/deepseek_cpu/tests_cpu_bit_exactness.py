"""Check every recorded actual S8 projection and selected native boundaries.

Private captures stay local. Reports contain public selectors and aggregate
counts only; they contain no values, private-content hashes, roots or tokens.
No training or proof generation occurs. Native compiled FTZ diagnostics are
separately opt-in and report every discrepancy rather than claiming equality.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import stat
import time
import unittest

try:
    from . import tests_cpu_exact_oracle as oracle, tests_cpu_native_oracle as native
except ImportError:
    import tests_cpu_exact_oracle as oracle
    import tests_cpu_native_oracle as native

PROFILE='deepseek-v3-inspired-ozaki-cpu-fp32-moments-s8-v2'
PLAN='d3c28f48c36fcd80c25c6e784587a330ff583e42a874e8dab76da856998b414d'
LAYOUT='8e29e2611a0d40664abb2442820fa1186140d5674c0899cd9b44e60ebd9feeb6'
F='root/e0079:scan/iter0000/'
B='root/e0148:scan/iter0000/e0000:remat2/body/'


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def read_capture(path):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        info=os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_mode&0o777!=0o600 or info.st_nlink!=1 or info.st_size>32<<20:
            raise ValueError('private capture file policy')
        raw=f.read((32<<20)+1)
    value=json.loads(raw)
    if value.get('schema')!='tiny792-prover-private-step-capture-v1':
        raise ValueError('current private capture schema required')
    return value


def raw_tensor(value):
    if value.get('dtype') not in ('f32','i32','u32'):
        raise ValueError('private tensor word encoding')
    words=value.get('words_hex')
    if type(words) is not list or any(type(w) is not str or len(w)!=8 for w in words):
        raise ValueError('private tensor words')
    return [int(w,16) for w in words]


def compare(label,actual,expected):
    if type(actual) is not list or len(actual)!=len(expected):
        raise ValueError('numerical boundary length mismatch')
    return {'boundary':label,'words_checked':len(expected),
            'mismatches':sum(a!=b for a,b in zip(actual,expected))}


class Trace:
    def __init__(self,payload):
        layout=payload['layout']
        if (layout.get('profile_id')!=PROFILE or layout.get('plan_sha256')!=PLAN or
                hashlib.sha256(canonical(layout)).hexdigest()!=LAYOUT):
            raise ValueError('current pinned trace profile/layout required')
        self.words=payload['words'];self.entries={e['semantic_id']:e for e in layout['entries']}
        self.roles={}
        for e in layout['entries']:
            if e['role'].startswith('projection-'):
                if e['role'] in self.roles:raise ValueError('duplicate structural projection role')
                self.roles[e['role']]=e['semantic_id']
        if len(self.words)!=152646 or len(self.entries)!=1949:
            raise ValueError('current trace census')
        if not payload.get('provenance',{}).get('baseline_endpoint_bit_equal'):
            raise ValueError('actual compiled endpoint provenance required')

    def get(self,name,count,dtype=None):
        entry=self.entries[name]
        if entry['count']!=count or dtype is not None and entry['dtype']!=dtype:
            raise ValueError('fixed native boundary geometry')
        return self.words[entry['offset']:entry['offset']+count]

    def role(self,name,count):
        return self.get(self.roles[name],count)


def path(prefix,name):return prefix+name+'/out0'


def native_checks(trace):
    rows=[]
    norm_specs=[
        ('input-rms-forward',F,'e0010:convert_element_type',path(F,'e0007:name'),
         ['e0012:reduce_sum','e0014:add','e0015:rsqrt','e0019:convert_element_type','e0021:mul']),
        ('post-attention-rms-forward',F,'e0085:convert_element_type',path(F,'e0008:name'),
         ['e0087:reduce_sum','e0089:add','e0090:rsqrt','e0094:convert_element_type','e0096:mul']),
        ('final-rms-forward','root/','e0080:convert_element_type','root/e0013:convert_element_type/out0',
         ['e0083:reduce_sum','e0085:add','e0086:rsqrt','e0092:convert_element_type','e0094:mul']),
        ('input-rms-remat',B,'e0010:convert_element_type',path(B,'e0007:name'),
         ['e0013:reduce_sum','e0015:add','e0016:rsqrt','e0022:convert_element_type','e0024:mul']),
        ('post-attention-rms-remat',B,'e0131:convert_element_type',path(B,'e0008:name'),
         ['e0134:reduce_sum','e0136:add','e0137:rsqrt','e0143:convert_element_type','e0145:mul'])]
    for label,pre,x,gain,targets in norm_specs:
        expected=native.norm_forward(trace.get(path(pre,x),64,'f32'),trace.get(gain,8,'bf16'))
        for (field,words),target in zip(expected.items(),targets):
            rows.append(compare(label+'.'+field,trace.get(path(pre,target),len(words)),words))
    for label,pre,x,gain,dy,skip,rms,dx,dgain in [
        ('final-rms-vjp','root/','e0080:convert_element_type','e0013:convert_element_type','e0131:reshard',None,'e0147:convert_element_type','e0147:convert_element_type','e0135:reduce_sum'),
        ('post-attention-rms-vjp',B,'e0131:convert_element_type','e0008:name','e0183:add_any',B+'input0012','e0199:convert_element_type','e0200:add_any','e0187:reduce_sum'),
        ('input-rms-vjp',B,'e0010:convert_element_type','e0007:name','e0270:add_any',path(B,'e0200:add_any'),'e0286:convert_element_type','e0287:add_any','e0274:reduce_sum')]:
        expected=native.norm_backward(trace.get(path(pre,x),64,'f32'),trace.get(path(pre,gain),8,'bf16'),
                                     trace.get(path(pre,dy),64,'bf16'),trace.get(skip,64,'bf16') if skip else None)
        for field,target in [('rms_dx',rms),('dx',dx),('dgain',dgain)]:
            if field=='dx' and rms==dx:continue
            rows.append(compare(label+'.'+field,trace.get(path(pre,target),len(expected[field]),'bf16'),expected[field]))
        frontier_targets=({'gained':'e0136:convert_element_type','row_dot':'e0140:reduce_sum','inverse_variance':'e0087:div','materialized_raw':'e0146:add_any'} if pre=='root/' else
                          {'gained':'e0188:convert_element_type','row_dot':'e0192:reduce_sum','inverse_variance':'e0138:div','materialized_raw':'e0198:add_any'} if label.startswith('post') else
                          {'gained':'e0275:convert_element_type','row_dot':'e0279:reduce_sum','inverse_variance':'e0017:div','materialized_raw':'e0285:add_any'})
        for field,target in frontier_targets.items():
            rows.append(compare(label+'.native-frontier.'+field,trace.get(path(pre,target),len(expected[field]),'f32'),expected[field]))
    for label,pre,q,k,qrot,qs,krot,back in [
        ('rope-forward',F,'e0028:convert_element_type','e0035:convert_element_type','e0049:add','e0060:mul','e0056:add',False),
        ('rope-remat-and-vjp',B,'e0031:convert_element_type','e0038:convert_element_type','e0069:add','e0104:mul','e0090:add',True)]:
        expected=native.rope(trace.get(path(pre,q),64,'bf16'),trace.get(path(pre,k),64,'bf16'),
                             trace.get(path(pre,'e0228:dot_general'),64,'bf16') if back else None,
                             trace.get(path(pre,'e0227:dot_general'),64,'bf16') if back else None)
        targets={'q_rot':qrot,'q_scaled':qs,'k_rot':krot,'q_scaled_gradient':'e0229:mul','dq':'e0248:add_any','dk':'e0240:add_any','dq_raw':'e0264:convert_element_type','dk_raw':'e0256:convert_element_type'}
        for field,words in expected.items():
            rows.append(compare(label+'.'+field,trace.get(path(pre,targets[field]),64,'f32' if field.endswith('_raw') else 'bf16'),words))
    expected=native.embedding(trace.get('root/e0017:reshard/out0',8,'i32'),trace.get('root/e0016:reshard/out0',64,'bf16'),trace.get('root/e0150:reshard/out0',64,'bf16'))
    rows.append(compare('embedding.gather',trace.get('root/e0022:gather/out0',64,'bf16'),expected['activations']))
    rows.append(compare('embedding.scatter-vjp',trace.get('root/e0152:scatter-add/out0',64,'bf16'),expected['gradients']))
    mlp_specs=[
        ('mlp-forward',F,'e0102:convert_element_type','e0109:convert_element_type',
         'e0103:jit/body/e0000:logistic','e0103:jit/body/e0001:mul','e0110:mul',False),
        ('mlp-remat-and-vjp',B,'e0151:convert_element_type','e0158:convert_element_type',
         'e0152:jit/body/e0000:logistic','e0152:jit/body/e0003:mul','e0159:mul',True)]
    for label,pre,gate,up,sig,silu,hidden,back in mlp_specs:
        dy=trace.get(path(pre,'e0167:reshape'),128,'bf16') if back else None
        expected=native.mlp(trace.get(path(pre,gate),128,'bf16'),trace.get(path(pre,up),128,'bf16'),dy)
        targets={'sigmoid':sig,'silu':silu,'hidden':hidden,'gate_gradient':'e0177:jit','up_gradient':'e0169:mul'}
        for field,words in expected.items():
            rows.append(compare(label+'.'+field,trace.get(path(pre,targets[field]),len(words),'bf16'),words))
        if back:
            rows.append(compare(label+'.gate-body-alias',trace.get(path(pre,'e0177:jit/body/e0003:add_any'),128,'bf16'),expected['gate_gradient']))
    dots=[
        ('attention-qk-forward',path(F,'e0060:mul'),path(F,'e0058:transpose'),False,True,True,False,path(F,'e0061:dot_general')),
        ('attention-pv-forward',path(F,'e0073:div'),path(F,'e0059:transpose'),False,False,True,False,path(F,'e0074:dot_general')),
        ('head-logits','root/e0114:shard_map/body/e0000:reshape/out0','root/e0114:shard_map/body/input0002',False,False,False,False,'root/e0114:shard_map/body/e0002:dot_general/out0'),
        ('head-weight-vjp-eigen','root/e0129:shard_map/body/e0006:add_any/out0','root/e0129:shard_map/body/input0002',True,False,False,True,'root/e0129:shard_map/body/e0007:dot_general/out0'),
        ('head-input-vjp','root/e0129:shard_map/body/e0006:add_any/out0','root/e0129:shard_map/body/input0001',False,True,False,False,'root/e0129:shard_map/body/e0010:dot_general/out0'),
        ('attention-qk-remat',path(B,'e0104:mul'),path(B,'e0092:transpose'),False,True,True,False,path(B,'e0105:dot_general')),
        ('attention-pv-remat',path(B,'e0118:div'),path(B,'e0093:transpose'),False,False,True,False,path(B,'e0120:dot_general')),
        ('attention-value-vjp',path(B,'e0209:reshape'),path(B,'e0118:div'),True,False,True,False,path(B,'e0210:dot_general')),
        ('attention-probability-vjp',path(B,'e0209:reshape'),path(B,'e0093:transpose'),False,True,True,False,path(B,'e0212:dot_general')),
        ('attention-key-vjp',path(B,'e0226:jit'),path(B,'e0104:mul'),True,False,True,False,path(B,'e0227:dot_general')),
        ('attention-query-vjp',path(B,'e0226:jit'),path(B,'e0092:transpose'),False,False,True,False,path(B,'e0228:dot_general'))]
    for label,a,b,ta,tb,rounded,eigen,target in dots:
        expected=native.native_dot(trace.get(a,64),trace.get(b,64),ta,tb,rounded,eigen)
        rows.append(compare(label,trace.get(target,64),expected))
    for label,pre,score,maxi,exp,denom,prob,back in [
        ('attention-probabilities-forward',F,'e0061:dot_general','e0063:reduce_max','e0068:exp','e0072:convert_element_type','e0073:div',False),
        ('attention-probabilities-remat-and-vjp',B,'e0105:dot_general','e0108:reduce_max','e0113:exp','e0117:convert_element_type','e0118:div',True)]:
        incoming=trace.get(path(pre,'e0212:dot_general'),64,'bf16') if back else None
        expected=native.attention(trace.get(path(pre,score),64,'bf16'),incoming)
        targets={'maximum':maxi,'exps_bf16':exp,'denominators':denom,'probabilities':prob,'score_gradient':'e0226:jit','exps_fp32':'e0114:convert_element_type' if back else 'e0069:convert_element_type'}
        for field,words in expected.items():
            rows.append(compare(label+'.'+field,trace.get(path(pre,targets[field]),len(words),'f32' if field=='exps_fp32' else 'bf16'),words))
    for label,pre,left,right,raw,rounded in [
        ('attention-residual-forward',F,'e0009:name','e0083:convert_element_type','e0085:convert_element_type','e0084:add'),
        ('attention-residual-remat',B,'e0009:name','e0129:convert_element_type','e0131:convert_element_type','e0130:add'),
        ('mlp-residual',F,'e0084:add','e0116:convert_element_type',None,'e0117:add'),
        ('mlp-input-adjoint',B,'e0175:reshape','e0182:reshape',None,'e0183:add_any'),
        ('post-attention-adjoint',B,'input0012','e0199:convert_element_type','e0201:convert_element_type','e0200:add_any'),
        ('key-value-input-adjoint',B,'e0254:reshape','e0261:reshape',None,'e0262:add_any'),
        ('query-key-value-input-adjoint',B,'e0262:add_any','e0269:reshape',None,'e0270:add_any'),
        ('embedding-residual-adjoint',B,'e0200:add_any','e0286:convert_element_type',None,'e0287:add_any')]:
        def p(name):return pre+name if name.startswith('input') else path(pre,name)
        result=[native.nadd(a,b) for a,b in zip(trace.get(p(left),64,'bf16'),trace.get(p(right),64,'bf16'))]
        if raw:rows.append(compare(label+'.native-raw',trace.get(p(raw),64,'f32'),result))
        rows.append(compare(label+'.bf16',trace.get(p(rounded),64,'bf16'),list(map(native.cast,result))))
    result=[native.nmul(a,b) for a,b in zip(trace.get(path(B,'e0152:jit'),128,'bf16'),trace.get(path(B,'e0167:reshape'),128,'bf16'))]
    rows.append(compare('mlp-up-adjoint.native-raw',trace.get(path(B,'e0171:convert_element_type'),128,'f32'),result))
    expected=native.loss(trace.get('root/e0114:shard_map/body/e0002:dot_general/out0',64,'f32'),trace.get('root/e0017:reshard/out0',8,'i32'))
    targets={'labels':'root/e0096:jit/out0','exponentials':'root/e0114:shard_map/body/e0004:cond/out1',
             'denominators':'root/e0114:shard_map/body/e0004:cond/out2',
             'target_logits':'root/e0114:shard_map/body/e0015:gather/out0',
             'row_loss':'root/e0114:shard_map/body/e0016:sub/out0','loss':'root/e0123:add/out0',
             'logits_grad':'root/e0129:shard_map/body/e0006:add_any/out0'}
    for field,words in expected.items():
        rows.append(compare('loss.'+field,trace.get(targets[field],len(words)),words))
    return rows


def check_step(value):
    step=value['step']
    if step not in (1,2):raise ValueError('actual two-step count')
    rows=[];events=value['projection_components_with_replay'];seen=Counter();trace=Trace(value['trace'])
    expected_shapes={i:([8,8,8] if i<=3 else [8,16,8] if i<=5 else [8,8,16]) for i in range(7)}
    for event in events:
        p=event['projection'];shape=event['shape']
        if type(p) is not int or p not in expected_shapes or shape!=expected_shapes[p]:
            raise ValueError('fixed seven projection geometry')
        seen[p]+=1
        expected=oracle.projection(shape,event['x'],event['w'],event['d'])
        offset=0
        for direction,words in expected.items():
            rows.append(compare(f'projection{p}.event{seen[p]}.{direction}',event['outputs'][offset:offset+len(words)],words));offset+=len(words)
        if offset!=len(event['outputs']):raise ValueError('projection output census')
        # Diagnostic event lists are not independent evidence of training origin.
        # Bind every event's actual sources/results to the fixed semantic trace
        # roles produced by the endpoint-checked compiled training replay.
        prefix=f'projection-{p}.'
        bindings=[('forward.input',event['x']),('forward.master-weight',event['w']),
                  ('backward.incoming-bf16',[oracle.bf16(w) for w in event['d']]),
                  ('forward.output-bf16',expected['forward']),
                  ('backward.dx.output-bf16',expected['dX']),
                  ('backward.dw.accumulator',expected['dW'])]
        for role,words in bindings:
            rows.append(compare(f'projection{p}.event{seen[p]}.trace-link.{role}',trace.role(prefix+role,len(words)),words))
    if set(seen)!=set(range(7)) or any(n<2 for n in seen.values()):
        raise ValueError('all seven baseline and replay projection events required')
    state=value['incoming'];layout=state['masters']['layout']
    if sum(row['words'] for row in layout)!=792 or len(layout)!=12:
        raise ValueError('fixed master layout')
    decay=[]
    for row in layout:
        decay.extend([not ('embeddings' in row['name'] or 'norm' in row['name'])]*row['words'])
    if sum(decay)!=704:raise ValueError('fixed optimizer decay inventory')
    counts=raw_tensor(state['counters'])
    if len(counts)!=3 or counts!=[step-1]*3:raise ValueError('actual optimizer counter state')
    expected=oracle.optimizer(raw_tensor(state['masters']),raw_tensor(value['gradients']),
                              raw_tensor(state['m']),raw_tensor(state['v']),counts[0],raw_tensor(state['lr'])[0],decay)
    for field,words in expected.items():
        actual=raw_tensor(value['outgoing'][field] if field in ('masters','m','v') else value[field])
        rows.append(compare('optimizer.'+field,actual,words))
    with native.rounding_window_scan() as window_scan:
        rows.extend(native_checks(trace))
    return {'step':step,'projection_events_checked':len(events),'projection_events_per_role':dict(sorted(seen.items())),
            'all_seven_actual_S8_geometries_checked':True,'all_recorded_projection_events_checked':True,
            'native_rounding_window_scan':{'scope':'independent reconstruction of listed required native schedules; evaluations can repeat forward subexpressions; not physical instructions',
                'criterion':'exact nonzero magnitude in [2^-126-2^-150,2^-126) for native Mul/Div/Fma after input flush',
                'operations':window_scan,'candidate_window_hits':sum(v['candidate_window_hits'] for v in window_scan.values()),
                'native_policy':native.NATIVE_FTZ_POLICY,'input_domain_restricted':False},
            'boundaries':rows,'words_checked':sum(r['words_checked'] for r in rows),
            'mismatches':sum(r['mismatches'] for r in rows)}


def write_report(path,report):
    path=Path(path)
    parent=path.parent.stat()
    if stat.S_IMODE(parent.st_mode)!=0o700:raise ValueError('private report directory mode')
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'wb') as f:f.write(canonical(report)+b'\n');f.flush();os.fsync(f.fileno())


def analyze_captures(paths):
    if len(paths)!=2:raise ValueError('two current actual captures required')
    start=time.monotonic();captures=list(map(read_capture,paths))
    if [v['step'] for v in captures]!=[1,2] or captures[0]['outgoing']!=captures[1]['incoming']:
        raise ValueError('actual capture handoff')
    results=[check_step(v) for v in captures]
    mismatches=sum(v['mismatches'] for v in results)
    report={'schema':'cpu-bit-exact-independent-actual-values-v1','profile_id':PROFILE,
            'oracle':'test-only Python integer/Fraction binary32 and independently enumerated E4 codebook',
            'expected_values_use_production_numerical_helpers':False,
            'comparison':'all raw words at listed boundaries; no tolerances',
            'counting_note':'word counts count comparisons; aliases and repeated original/replay events can reference the same semantic word more than once',
            'steps':results,'mismatches':mismatches,'all_listed_boundaries_match':mismatches==0,
            'elapsed_seconds':time.monotonic()-start,'actual_training_captures_used':True,
            'training_executed_by_this_checker':False,'proofs_generated':False,'full_chain_run':False,
            'all_native_original_hardware_intermediates_claimed':False,
            'independent_native_scope':'five RMS forward/remat instances and all three RMS VJPs; both RoPE instances and VJP; embedding gather/scatter; eleven native dots; both attention probability instances and VJP; both MLP instances and VJP; shifted loss and VJP',
            'native_scope_exclusions':['diagnostic raw-code/i64 proof bridge','physical original XLA instruction-internal trace'],
            'whole_training_verified':False,'end_to_end_zero_knowledge_claim':False}
    return report


def compiled_native_ftz_diagnostics():
    """Runtime-argument primitive/expression probes for the pinned CPU policy.

    The same 8x8 compiled multiply-add executable is checked with a numerical
    discriminator whose fused and separate results differ. This confirms fused
    result semantics for these probes; source/HLO alone is never treated as
    evidence of physical FMA instruction emission or universal equivalence.
    Public raw canaries are safe to record; no private capture is consulted.
    """
    import platform
    import jax
    import numpy as np
    try:
        from .provenance import verify_reference
    except ImportError:
        from marin_fp8_cpu.deepseek_cpu.provenance import verify_reference
    verify_reference()
    if platform.system()!='Darwin' or platform.machine()!='arm64' or jax.default_backend()!='cpu' or jax.config.jax_enable_x64:
        raise ValueError('pinned native CPU diagnostic host required')
    jax.config.update('jax_enable_compilation_cache',False)
    cases=[
        ('multiply-halfway-positive','mul',0x3f7fffff,0x00800000,0),
        ('multiply-halfway-negative','mul',0xbf7fffff,0x00800000,0),
        ('multiply-below-halfway-positive','mul',0x3f7ffffe,0x00800000,0),
        ('multiply-below-halfway-negative','mul',0xbf7ffffe,0x00800000,0),
        ('multiply-above-min-normal-positive','mul',0x3f800001,0x00800000,0),
        ('multiply-above-min-normal-negative','mul',0xbf800001,0x00800000,0),
        ('multiply-min-normal-control','mul',0x3f800000,0x00800000,0),
        ('multiply-negative-min-normal-control','mul',0xbf800000,0x00800000,0),
        ('multiply-subnormal-input-positive','mul',0x007fffff,0x4b800000,0),
        ('multiply-subnormal-input-negative','mul',0x807fffff,0x4b800000,0),
        ('multiply-negative-zero','mul',0x80000000,0x3f800000,0),
        ('divide-halfway-positive','div',0x00ffffff,0x40000000,0),
        ('divide-halfway-negative','div',0x80ffffff,0x40000000,0),
        ('divide-below-halfway-positive','div',0x00fffffe,0x40000000,0),
        ('divide-below-halfway-negative','div',0x80fffffe,0x40000000,0),
        ('divide-above-min-normal-positive','div',0x01000001,0x40000000,0),
        ('divide-above-min-normal-negative','div',0x81000001,0x40000000,0),
        ('divide-min-normal-control','div',0x01000000,0x40000000,0),
        ('divide-negative-min-normal-control','div',0x81000000,0x40000000,0),
        ('divide-subnormal-numerator','div',0x007fffff,0x00800000,0),
        ('divide-negative-zero','div',0x80000000,0x3f800000,0),
        ('multiply-add-halfway-positive','mul-add-expression',0x3f7fffff,0x00800000,0),
        ('multiply-add-halfway-negative','mul-add-expression',0xbf7fffff,0x00800000,0),
        ('multiply-add-tiny-negative-cancellation','mul-add-expression',0x3f7fffff,0x00800000,0x80800000),
        ('multiply-add-tiny-positive-cancellation','mul-add-expression',0xbf7fffff,0x00800000,0x00800000),
        ('multiply-add-no-product-preflush','mul-add-expression',0x00800000,0x3f000000,0x00800000),
        ('multiply-add-exact-cancellation','mul-add-expression',0x3f800000,0x00800000,0x80800000),
        ('multiply-add-negative-zero','mul-add-expression',0x80000000,0x3f800000,0x80000000),
        ('multiply-add-subnormal-product-input','mul-add-expression',0x007fffff,0x7e800000,0xbf800000),
        ('multiply-add-subnormal-addend-input','mul-add-expression',0x3f800000,0x00800000,0x807fffff),
        ('multiply-add-min-normal-control','mul-add-expression',0x3f800000,0x00800000,0),
        ('multiply-add-fused-rounding-discriminator','mul-add-expression',0x3f800001,0x3f7fffff,0xbf800000)]
    functions={'mul':jax.jit(lambda a,b,c:a*b),
               'div':jax.jit(lambda a,b,c:a/b),
               'mul-add-expression':jax.jit(lambda a,b,c:a*b+c)}
    specimen=np.zeros((8,8),dtype=np.float32)
    compiled={operation:function.lower(specimen,specimen,specimen).compile()
              for operation,function in functions.items()}
    rows=[]
    for label,operation,a,b,c in cases:
        arguments=[np.full((8,8),word,dtype=np.uint32).view(np.float32) for word in (a,b,c)]
        result=np.asarray(jax.device_get(compiled[operation](*arguments)),dtype=np.float32).view(np.uint32).reshape(-1)
        expected=(native.nmul(a,b) if operation=='mul' else native.ndiv(a,b) if operation=='div' else native.nfma(a,b,c))
        fa,fb,fc=map(oracle.flush,(a,b,c))
        gradual=(oracle.mul(fa,fb) if operation=='mul' else oracle.div(fa,fb) if operation=='div' else oracle.fma(fa,fb,fc))
        native_words=sorted({int(word) for word in result})
        row={'case':label,'operation':operation,'shape':[8,8],'public_input_words':[f'{word:08x}' for word in (a,b,c)],
             'declared_rne_then_FTZ_word':f'{gradual:08x}',
             'native_before_round_FTZ_word':f'{expected:08x}',
             'native_result_words':[f'{word:08x}' for word in native_words],
             'words_checked':64,'mismatches':sum(int(word)!=expected for word in result),
             'legacy_after_round_policy_mismatches':sum(int(word)!=gradual for word in result),
             'FMA_instruction_emission_asserted':False}
        if label=='multiply-add-fused-rounding-discriminator':
            separate=native.nadd(native.nmul(a,b),c)
            row['separate_multiply_add_word']=f'{separate:08x}'
            row['fused_semantics_confirmed']=expected!=separate and all(int(word)==expected for word in result)
        rows.append(row)
    mismatches=sum(row['mismatches'] for row in rows)
    legacy_mismatches=sum(row['legacy_after_round_policy_mismatches'] for row in rows)
    fused=next(row['fused_semantics_confirmed'] for row in rows if row['case']=='multiply-add-fused-rounding-discriminator')
    if not fused:raise ValueError('compiled multiply-add fused-result discriminator failed')
    return {'schema':'cpu-native-ftz-window-diagnostic-v2','profile_id':PROFILE,
            'native_arithmetic_policy':native.NATIVE_FTZ_POLICY,
            'scope':'actual native compiled production-shape primitive/expression probes; public canaries only',
            'cases':rows,'mismatches':mismatches,'all_probed_inputs_bit_equal':mismatches==0,
            'fused_result_semantics_confirmed_by_discriminator':fused,
            'legacy_after_round_policy_mismatches':legacy_mismatches,
            'legacy_after_round_policy_discrepancy_reproduced':legacy_mismatches>0,
            'training_executed':False,'proofs_generated':False,'full_chain_run':False,
            'callback_guard_used_for_native_primitives':False,'whole_training_verified':False}


class NativeUnderflowModelTests(unittest.TestCase):
    def test_native_rule_differs_from_gradual_callback_rounding(self):
        cases=[(native.nmul,(0x3f7fffff,0x00800000),0,oracle.MIN_NORMAL),
               (native.nmul,(0xbf7fffff,0x00800000),oracle.SIGN,oracle.SIGN|oracle.MIN_NORMAL),
               (native.ndiv,(0x00ffffff,0x40000000),0,oracle.MIN_NORMAL),
               (native.ndiv,(0x80ffffff,0x40000000),oracle.SIGN,oracle.SIGN|oracle.MIN_NORMAL),
               (native.nfma,(0x3f7fffff,0x00800000,0),0,oracle.MIN_NORMAL)]
        gradual={native.nmul:oracle.mul,native.ndiv:oracle.div,native.nfma:oracle.fma}
        for operation,args,expected,old in cases:
            with self.subTest(operation=operation.__name__,args=args):
                self.assertEqual(operation(*args),expected)
                self.assertEqual(gradual[operation](*args),old)

    def test_native_signed_zero_cancellation_and_fused_product(self):
        self.assertEqual(native.nmul(0x807fffff,0x4b800000),oracle.SIGN)
        self.assertEqual(native.ndiv(0x007fffff,oracle.MIN_NORMAL),0)
        self.assertEqual(native.nfma(0x3f7fffff,oracle.MIN_NORMAL,oracle.SIGN|oracle.MIN_NORMAL),oracle.SIGN)
        self.assertEqual(native.nfma(0xbf7fffff,oracle.MIN_NORMAL,oracle.MIN_NORMAL),0)
        self.assertEqual(native.nfma(oracle.ONE,oracle.MIN_NORMAL,oracle.SIGN|oracle.MIN_NORMAL),0)
        self.assertEqual(native.nfma(oracle.SIGN,oracle.ONE,oracle.SIGN),oracle.SIGN)
        # Native FMA flushes the final exact result, never the unrounded product.
        self.assertEqual(native.nfma(oracle.MIN_NORMAL,0x3f000000,oracle.MIN_NORMAL),0x00c00000)
        self.assertEqual(native.nmul(oracle.MIN_NORMAL,0x3f000000),0)
        self.assertEqual(native.nmul(oracle.ONE,oracle.MIN_NORMAL),oracle.MIN_NORMAL)
        self.assertEqual(native.nfma(0x007fffff,0x7e800000,0xbf800000),0xbf800000)
        self.assertEqual(native.nfma(oracle.ONE,oracle.MIN_NORMAL,0x807fffff),oracle.MIN_NORMAL)
        with self.assertRaises(ValueError):native.ndiv(oracle.ONE,0x007fffff)

    def test_fused_rounding_discriminator_is_decisive(self):
        a,b,c=0x3f800001,0x3f7fffff,0xbf800000
        self.assertEqual(native.nfma(a,b,c),0x337ffffe)
        self.assertEqual(native.nadd(native.nmul(a,b),c),0)


class ActualCaptureNumericsTests(unittest.TestCase):
    def test_actual_two_step_raw_words_match_independent_oracles(self):
        directory=os.environ.get('DEEPSEEK_BIT_EXACT_CAPTURE_DIR')
        if directory is None:
            self.skipTest('set DEEPSEEK_BIT_EXACT_CAPTURE_DIR to two fresh current CPU captures')
        # A configured path is never silently skipped or replaced with public
        # synthetic data. The actual private API/schema/profile is required.
        self.assertTrue(directory,'configured actual capture directory is empty')
        report=analyze_captures([Path(directory)/f'step-{step}.private.json' for step in (1,2)])
        output=os.environ.get('DEEPSEEK_BIT_EXACT_REPORT_DIR')
        if output is not None:
            write_report(Path(output)/'independent-actual-values.json',report)
        self.assertEqual(report['mismatches'],0,'actual raw-word numerical mismatch; inspect private aggregate report')
        self.assertTrue(report['all_listed_boundaries_match'])

    def test_native_compiled_FTZ_diagnostic_is_recorded_separately(self):
        enabled=os.environ.get('DEEPSEEK_CPU_NATIVE_DIAGNOSTICS')
        if enabled is None:
            self.skipTest('set DEEPSEEK_CPU_NATIVE_DIAGNOSTICS=1 for the separate native FTZ diagnostic')
        self.assertEqual(enabled,'1','configured native diagnostic flag is invalid')
        report=compiled_native_ftz_diagnostics()
        output=os.environ.get('DEEPSEEK_BIT_EXACT_REPORT_DIR')
        if output is not None:
            write_report(Path(output)/'native-ftz-window.json',report)
        self.assertEqual(report['mismatches'],0,'native underflow policy mismatch')
        self.assertTrue(report['all_probed_inputs_bit_equal'])
        self.assertTrue(report['fused_result_semantics_confirmed_by_discriminator'])
        # Retain decisive evidence that the old after-round FTZ rule is distinct.
        self.assertTrue(report['legacy_after_round_policy_discrepancy_reproduced'])
        self.assertGreater(report['legacy_after_round_policy_mismatches'],0)
        controls=[row for row in report['cases'] if row['case'].endswith('-control')]
        self.assertTrue(controls)
        self.assertTrue(all(row['mismatches']==0 for row in controls))


class ConfigurationTests(unittest.TestCase):
    def test_configured_empty_capture_path_fails_instead_of_skipping(self):
        from unittest.mock import patch
        result=unittest.TestResult()
        with patch.dict(os.environ,{'DEEPSEEK_BIT_EXACT_CAPTURE_DIR':''}):
            ActualCaptureNumericsTests('test_actual_two_step_raw_words_match_independent_oracles').run(result)
        self.assertEqual(len(result.skipped),0)
        self.assertEqual(len(result.failures),1)
        self.assertEqual(len(result.errors),0)

    def test_prior_trace_profile_is_rejected_before_private_words_are_read(self):
        with self.assertRaises(ValueError):
            Trace({'layout':{'profile_id':'deepseek-v3-inspired-ozaki-cpu-fp32-moments-s8-v1'}})


class CliGateSelectionTests(unittest.TestCase):
    """Mocked CLI/report plumbing only; these do not test any arithmetic."""
    def exercise(self,actual_mismatches,native_mismatches,strict):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        import sys
        module=sys.modules[__name__]
        actual={'schema':'PUBLIC-MOCK-CLI-PLUMBING-NOT-NUMERICAL-EVIDENCE',
                'mismatches':actual_mismatches,'all_listed_boundaries_match':actual_mismatches==0}
        diagnostic={'mismatches':native_mismatches,'all_probed_inputs_bit_equal':native_mismatches==0,
                    'scope':'PUBLIC-MOCK-CLI-PLUMBING-NOT-NUMERICAL-EVIDENCE'}
        argv=['--step','PUBLIC-MOCK-STEP-1','--step','PUBLIC-MOCK-STEP-2','--output','PUBLIC-MOCK-OUTPUT']
        if strict:argv.append('--require-native-equivalence')
        with patch.object(module,'analyze_captures',return_value=actual) as analyze, \
             patch.object(module,'compiled_native_ftz_diagnostics',return_value=diagnostic) as native_probe, \
             patch.object(module,'write_report') as writer,redirect_stdout(StringIO()):
            code=main(argv)
        analyze.assert_called_once_with(['PUBLIC-MOCK-STEP-1','PUBLIC-MOCK-STEP-2'])
        writer.assert_called_once()
        self.assertEqual(writer.call_args.args[0],'PUBLIC-MOCK-OUTPUT')
        self.assertIs(writer.call_args.args[1],actual)
        if strict:native_probe.assert_called_once_with()
        else:native_probe.assert_not_called()
        return code,actual

    def test_actual_only_CLI_never_claims_native_equivalence(self):
        code,report=self.exercise(0,1,False)
        self.assertEqual(code,0)
        self.assertIs(report['strict_gate_evaluated'],False)
        self.assertIsNone(report['strict_gate_passed'])
        self.assertTrue(report['native_equivalence_not_claimed'])
        self.assertNotIn('native_diagnostic',report)

    def test_strict_CLI_fails_for_any_actual_or_native_word_mismatch(self):
        for actual,native_count in [(0,1),(1,0),(1,1),(0,0)]:
            with self.subTest(actual_mismatches=actual,native_mismatches=native_count):
                code,report=self.exercise(actual,native_count,True)
                expected=actual==native_count==0
                self.assertEqual(code,0 if expected else 1)
                self.assertIs(report['strict_gate_evaluated'],True)
                self.assertIs(report['strict_gate_passed'],expected)
                self.assertEqual(report['native_diagnostic']['mismatches'],native_count)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step',action='append',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--require-native-equivalence',action='store_true',
                        help='also run the actual compiled native FTZ corpus and fail on any actual or native raw-word mismatch')
    args=parser.parse_args(argv)
    report=analyze_captures(args.step)
    mismatches=report['mismatches']
    report['strict_gate_evaluated']=args.require_native_equivalence
    report['strict_gate_passed']=None
    report['native_equivalence_not_claimed']=not args.require_native_equivalence
    report['strict_gate_scope']='actual captured boundaries plus finite compiled native FTZ corpus; no universal hardware-equivalence theorem'
    if args.require_native_equivalence:
        report['native_diagnostic']=compiled_native_ftz_diagnostics()
        report['strict_gate_passed']=mismatches==0 and report['native_diagnostic']['mismatches']==0
    write_report(args.output,report)
    summary={'schema':report['schema'],'steps_checked':2,'mismatches':mismatches,
             'all_listed_boundaries_match':mismatches==0,'proofs_generated':False,
             'strict_gate_evaluated':report['strict_gate_evaluated'],
             'strict_gate_passed':report['strict_gate_passed']}
    if args.require_native_equivalence:summary['native_mismatches']=report['native_diagnostic']['mismatches']
    print(json.dumps(summary,sort_keys=True))
    return int(not report['strict_gate_passed']) if args.require_native_equivalence else int(mismatches!=0)


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception:
        print('{"schema":"cpu-bit-exact-independent-check-failure-v1","status":"rejected","private_values_disclosed":false}')
        raise SystemExit(2) from None
