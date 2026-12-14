"""Independent test implementation of the pinned native CPU schedules.

All arithmetic is integer/Fraction binary32 arithmetic from exact_oracle.
Polynomial constants/order are PUBLIC numerical-spec inputs; production Rust
graphs, production Python arithmetic, JAX and hardware are not used here.
This is correspondence testing for those schedules, not a proof of arbitrary
XLA lowering or a correctly-rounded mathematical exp/log specification.
"""
from fractions import Fraction
from contextlib import contextmanager
from contextvars import ContextVar
try:
    from .tests_cpu_exact_oracle import (ONE,SIGN,MIN_NORMAL,exact,rne,flush,bf16,add,sub,mul,div,fma,sqrt_word,power2,transpose)
except ImportError:
    from tests_cpu_exact_oracle import (ONE,SIGN,MIN_NORMAL,exact,rne,flush,bf16,add,sub,mul,div,fma,sqrt_word,power2,transpose)


NATIVE_FTZ_POLICY='darwin-arm64-native-fp32-ftz-before-round-v1'
_ACTIVE_SCAN=ContextVar('test_only_native_rounding_scan',default=None)


@contextmanager
def rounding_window_scan():
    rows={op:{'operations':0,'rounded_minimum_normal_outputs':0,'candidate_window_hits':0,
              'positive_hits':0,'negative_hits':0} for op in ('Mul','Div','Fma')}
    token=_ACTIVE_SCAN.set(rows)
    try:yield rows
    finally:_ACTIVE_SCAN.reset(token)


def scanned(op,a,b,c,result):
    scan=_ACTIVE_SCAN.get()
    if scan is None:return result
    row=scan[op];row['operations']+=1
    if result&~SIGN!=MIN_NORMAL:return result
    row['rounded_minimum_normal_outputs']+=1
    value=exact(a)*exact(b) if op=='Mul' else exact(a)/exact(b) if op=='Div' else exact(a)*exact(b)+exact(c)
    magnitude=abs(value)
    if power2(-126)-power2(-150)<=magnitude<power2(-126):
        row['candidate_window_hits']+=1
        row['negative_hits' if value<0 else 'positive_hits']+=1
    return result


def nadd(a,b): return add(flush(a),flush(b))
def nsub(a,b): return sub(flush(a),flush(b))
def exact_tiny_result(value, gradual_result):
    """Native ARM FZ classifies exact nonzero magnitude before rounding.

    The gradual oracle stays independent and retains its original RNE policy.
    Preserve its exact-zero sign rules; only nonzero tiny exact results differ.
    """
    if value and abs(value)<power2(-126):
        return SIGN if value<0 else 0
    return gradual_result


def nmul(a,b):
    a,b=flush(a),flush(b)
    gradual=scanned('Mul',a,b,None,mul(a,b))
    return exact_tiny_result(exact(a)*exact(b),gradual)
def ndiv(a,b):
    a,b=flush(a),flush(b)
    gradual=scanned('Div',a,b,None,div(a,b))
    return exact_tiny_result(exact(a)/exact(b),gradual)
def nfma(a,b,c):
    a,b,c=flush(a),flush(b),flush(c)
    gradual=scanned('Fma',a,b,c,fma(a,b,c))
    return exact_tiny_result(exact(a)*exact(b)+exact(c),gradual)
def nsqrt(a): return sqrt_word(flush(a))
def cast(a): return bf16(a,False)
def badd(a,b): return cast(nadd(a,b))
def bsub(a,b): return cast(nsub(a,b))
def bmul(a,b): return cast(nmul(a,b))
def bdiv(a,b): return cast(ndiv(a,b))


def maximum(a,b):
    a,b=flush(a),flush(b)
    if exact(a)==exact(b)==0:
        return a & b
    return b if exact(a)<exact(b) else a


def exp_word(raw):
    x=flush(raw)
    x=max(exact(0xc2af999a),min(exact(x),exact(0x42b1999a)))
    x=rne(x)
    scaled=nfma(x,0x3fb8aa3b,0x3f000000)
    exponent=max(-127,min(exact(scaled).__floor__(),127))
    e=rne(exponent)
    reduced=nfma(e,0xbf318000,x)
    reduced=nfma(e,0x395e8083,reduced)
    p=nfma(reduced,0x39506967,0x3ab743ce)
    for coefficient in (0x3c088908,0x3d2aa9c1,0x3e2aaaaa,0x3f000000):
        p=nfma(p,reduced,coefficient)
    p=nfma(p,nmul(reduced,reduced),reduced)
    p=nadd(p,ONE)
    # The specification eagerly evaluates the safe branch even when n=-127.
    result=nmul(p,rne(power2(max(exponent,-126))))
    return 0 if exponent < -126 else result


def log_word(raw,separate=False):
    if raw & SIGN or raw < MIN_NORMAL:
        raise ValueError("native log positive-normal domain")
    exponent=rne(((raw>>23)&255)-126)
    mantissa=(raw&0x7fffff)|(126<<23)
    below=exact(mantissa)<exact(0x3f3504f3)
    reduced=nadd(nsub(mantissa,ONE),mantissa if below else 0)
    exponent=nsub(exponent,ONE if below else 0)
    square=nmul(reduced,reduced);cube=nmul(square,reduced)
    p0=nfma(reduced,0x3d9021bb,0xbdebd1b8)
    p1=nfma(reduced,0xbdfe5d4f,0x3e11e9bf)
    p2=nfma(reduced,0x3e4cceac,0xbe7ffffc)
    q0=nfma(p0,reduced,0x3def251a)
    q1=nfma(p1,reduced,0xbe2aae50)
    q2=nfma(p2,reduced,0x3eaaaaaa)
    q3=nfma(q0,cube,q1);q4=nfma(q3,cube,q2)
    q5=nfma(q4,cube,nmul(exponent,0xb95e8083))
    low=nadd(nfma(square,0xbf000000,reduced),q5)
    return nadd(low,nmul(exponent,0x3f318000)) if separate else nfma(exponent,0x3f318000,low)


def norm_forward(x,gain):
    if len(x)!=64 or len(gain)!=8: raise ValueError("native norm shape")
    sums=[];stabilized=[];inverse=[];normalized=[];output=[]
    for row in range(8):
        source=x[row*8:(row+1)*8]
        total=nmul(source[1],source[1]);total=nfma(source[0],source[0],total)
        for v in source[2:]:total=nfma(v,v,total)
        stable=nfma(total,0x3e000000,0x3727c5ac)
        inv=ndiv(ONE,nsqrt(stable))
        sums.append(total);stabilized.append(stable);inverse.append(inv)
        for value,g in zip(source,gain):
            normalized.append(cast(nmul(value,inv)))
            output.append(cast(nmul(cast(g),normalized[-1])))
    return {"sum_squares":sums,"stabilized_variance":stabilized,"inverse_rms":inverse,
            "normalized_bf16":normalized,"output_bf16":output}


def norm_backward(x,gain,dy,skip=None):
    if len(dy)!=64 or skip is not None and len(skip)!=64:raise ValueError('native norm VJP shape')
    forward=norm_forward(x,gain);dy=list(map(cast,dy));gain=list(map(cast,gain))
    rms=[];dx=[];gained_all=[];dots=[];ratios=[];raw_materialized=[]
    for row in range(8):
        gained=[nmul(gain[c],dy[row*8+c]) for c in range(8)]
        total=0
        for c,g in enumerate(gained):total=nfma(x[row*8+c],g,total)
        ratio=ndiv(forward['inverse_rms'][row],forward['stabilized_variance'][row])
        gained_all.extend(gained);dots.append(total);ratios.append(ratio)
        coefficient=nmul(nmul(total,nmul(ratio,0x3f000000)),0x3e800000)
        negative=nmul(0xbf800000,coefficient)
        for c,g in enumerate(gained):
            i=row*8+c
            combined=nfma(negative,x[i],nmul(forward['inverse_rms'][row],g))
            rounded=cast(combined)
            raw_materialized.append(nfma(forward['inverse_rms'][row],g,nmul(negative,x[i])) if skip is None else combined)
            rms.append(rounded)
            dx.append(rounded if skip is None else cast(nadd(cast(skip[i]),rounded)))
    dgain=[]
    for c in range(8):
        total=0
        for row in range(8):
            i=row*8+c
            total=badd(total,cast(nmul(dy[i],forward['normalized_bf16'][i])))
        dgain.append(total)
    return {'rms_dx':rms,'dx':dx,'dgain':dgain,'gained':gained_all,'row_dot':dots,
            'inverse_variance':ratios,'materialized_raw':raw_materialized}


def rope_tables():
    # Independent public theta10000 position calculation; no private input or
    # production RoPE table/helper is consulted. The final BF16 words are
    # compared at all production boundaries, not assumed from this derivation.
    import math
    sine=[];cosine=[]
    for row in range(8):
        for c in range(8):
            angle=row/(10000.0**(2*(c%4)/8))
            sine.append(cast(rne(Fraction.from_float(math.sin(angle)))))
            cosine.append(cast(rne(Fraction.from_float(math.cos(angle)))))
    return sine,cosine


def rope(q,k,dq=None,dk=None):
    if len(q)!=64 or len(k)!=64 or dq is not None and (len(dq)!=64 or dk is None or len(dk)!=64):
        raise ValueError('native RoPE shape')
    sine,cosine=rope_tables()
    def rotate(words):
        words=list(map(cast,words));out=[]
        for i,x in enumerate(words):
            other=i//8*8+(i%8+4)%8
            rotated=words[other]^SIGN if i%8<4 else words[other]
            out.append(badd(bmul(x,cosine[i]),bmul(rotated,sine[i])))
        return out
    qr,kr=rotate(q),rotate(k)
    result={'q_rot':qr,'q_scaled':[bmul(v,0x3eb50000) for v in qr],'k_rot':kr}
    if dq is not None:
        qg=[bmul(cast(v),0x3eb50000) for v in dq];kg=list(map(cast,dk))
        def backward(words):
            sin=[bmul(g,s) for g,s in zip(words,sine)];out=[];raw=[]
            for i,g in enumerate(words):
                other=i//8*8+(i%8+4)%8
                padded=badd(0,sin[other]) if i%8<4 else badd(cast(sin[other]^SIGN),0)
                combined=nadd(padded,bmul(g,cosine[i]));raw.append(combined);out.append(cast(combined))
            return out,raw
        dq_result,dq_raw=backward(qg);dk_result,dk_raw=backward(kg)
        result.update(q_scaled_gradient=qg,dq=dq_result,dk=dk_result,dq_raw=dq_raw,dk_raw=dk_raw)
    return result


def embedding(tokens,masters,incoming):
    if len(tokens)!=8 or any(type(t) is not int or not 0<=t<8 for t in tokens) or len(masters)!=64 or len(incoming)!=64:
        raise ValueError('native embedding shape/domain')
    activations=[cast(masters[t*8+c]) for t in tokens for c in range(8)]
    gradients=[0]*64
    for position,token in enumerate(tokens):
        for column in range(8):
            i=token*8+column
            gradients[i]=badd(incoming[position*8+column],gradients[i])
    return {'activations':activations,'gradients':gradients}


def native_dot(a,b,transpose_a=False,transpose_b=False,rounded=False,eigen_tail=False):
    if len(a)!=64 or len(b)!=64: raise ValueError("native dot shape")
    if transpose_a:a=transpose(a,8,8)
    if transpose_b:b=transpose(b,8,8)
    output=[]
    for row in range(8):
        for col in range(8):
            acc=0
            for k in range(8):acc=nfma(a[row*8+k],b[k*8+col],acc)
            if eigen_tail:acc=nfma(acc,ONE,0)
            output.append(cast(acc) if rounded else acc)
    return output


def mlp(gate,up,incoming=None):
    if len(gate)!=128 or len(up)!=128 or incoming is not None and len(incoming)!=128:
        raise ValueError("native MLP shape")
    sigmoid=[];silu=[];hidden=[];dg=[];du=[]
    for i,(x,u) in enumerate(zip(gate,up)):
        x,u=cast(x),cast(u)
        e=cast(exp_word(cast(x^SIGN)))
        sig=bdiv(ONE,badd(ONE,e));s=bmul(x,sig)
        sigmoid.append(sig);silu.append(s);hidden.append(bmul(s,u))
        if incoming is not None:
            dy=cast(incoming[i]);grad_silu=bmul(dy,u)
            direct=bmul(grad_silu,sig)
            through=bmul(bmul(x,grad_silu),bmul(sig,bsub(ONE,sig)))
            dg.append(badd(direct,through));du.append(bmul(dy,s))
    result={"sigmoid":sigmoid,"silu":silu,"hidden":hidden}
    if incoming is not None:result.update(gate_gradient=dg,up_gradient=du)
    return result


def attention(scores,incoming=None):
    if len(scores)!=64 or incoming is not None and len(incoming)!=64:
        raise ValueError("native attention shape")
    maxima=[];exps=[];exps_raw=[];denominators=[];probabilities=[];grads=[]
    # This literal is the pinned finite causal-mask word, not mathematical -inf.
    mask=rne(-998244352)
    for row in range(8):
        masked=[cast(scores[row*8+c]) if c<=row else mask for c in range(8)]
        maximum_word=masked[0]
        for v in masked[1:]:maximum_word=maximum(maximum_word,v)
        e=[exp_word(bsub(v,maximum_word)) for v in masked]
        e16=list(map(cast,e));denominator=0
        for v in e:denominator=nadd(denominator,v)
        denominator=cast(denominator);reciprocal=ndiv(ONE,denominator)
        maxima.append(maximum_word);exps.extend(e16);denominators.append(denominator)
        exps_raw.extend(e)
        probabilities.extend(bmul(v,reciprocal) for v in e16)
        if incoming is not None:
            inv=bdiv(ONE,bmul(denominator,denominator))
            dy=list(map(cast,incoming[row*8:(row+1)*8]));denom_grad=0
            for d,v in zip(dy,e16):denom_grad=badd(denom_grad,bmul(bmul(d,inv),v))
            denom_grad=cast(cast(denom_grad)^SIGN)
            for c,(d,v) in enumerate(zip(dy,e16)):
                g=bmul(badd(bmul(d,reciprocal),denom_grad),v)
                grads.append(g if c<=row else 0)
    result={"maximum":maxima,"exps_bf16":exps,"denominators":denominators,
            "probabilities":probabilities,"exps_fp32":exps_raw}
    if incoming is not None:result['score_gradient']=grads
    return result


def loss(logits,tokens):
    if len(logits)!=64 or len(tokens)!=8 or any(type(t) is not int or not 0<=t<8 for t in tokens):
        raise ValueError("native loss shape/token domain")
    labels=tokens[1:]+tokens[:1];seed=ndiv(ONE,rne(7))
    exps=[];denominators=[];targets=[];losses=[];grads=[];weighted=0
    for row in range(8):
        source=logits[row*8:(row+1)*8];maximum_word=flush(source[0])
        for v in source[1:]:maximum_word=maximum(maximum_word,v)
        e=[exp_word(nsub(v,maximum_word)) for v in source];denominator=0
        for v in e:denominator=nadd(denominator,v)
        target=source[labels[row]]
        ce=nsub(nadd(log_word(denominator,separate=row==0),maximum_word),target)
        mask=ONE if row<7 else 0
        weighted=nfma(ce,mask,weighted)
        scaled_seed=nmul(seed,mask);row_scale=ndiv(scaled_seed,denominator)
        negative_seed=nmul(0xbf800000,scaled_seed)
        for col,v in enumerate(e):
            grads.append(nfma(row_scale,v,negative_seed) if col==labels[row] else nmul(row_scale,v))
        exps.extend(e);denominators.append(denominator);targets.append(target);losses.append(ce)
    return {"labels":labels,"exponentials":exps,"denominators":denominators,
            "target_logits":targets,"row_loss":losses,"loss":[ndiv(weighted,rne(7))],"logits_grad":grads}
