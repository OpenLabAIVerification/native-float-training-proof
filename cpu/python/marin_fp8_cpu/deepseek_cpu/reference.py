"""Pinned Marin tiny Llama with a separately versioned Ozaki CPU recipe.

Only seven projection GEMMs use the host Ozaki callback. The embedding, RoPE,
attention, normalization, output head, and next-token loss use the pinned
Marin/Haliax/JAX implementation. FP32 projection master inputs intentionally
avoid the old BF16 cotangent cast on dW. AdamW is an explicit CPU callback,
with genuinely FP32 arrays for its persistent moments.
"""
from __future__ import annotations
import ctypes
import dataclasses
import math
import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp
import jmp
import ml_dtypes
import numpy as np
from haliax.nn import Linear
from levanter.layers.attention import AttentionMask
from levanter.models.lm_model import LmExample
from ..tiny_transformer import reference as original
from .backend import OzakiServer, bf16, f32
from .callback_fp import callback_arithmetic, gradual_rne

SEQUENCE_LENGTH = 8

_lib = ctypes.CDLL(None)
_fmaf = _lib.fmaf
_fmaf.argtypes = [ctypes.c_float,ctypes.c_float,ctypes.c_float]
_fmaf.restype = ctypes.c_float

@callback_arithmetic
def fma(a,b,c):
    return f32(_fmaf(float(a),float(b),float(c))).item()

def _q(codes,scales):
    return {"codes":np.asarray(codes,dtype=np.uint8),"scales":np.asarray(scales,dtype=np.float32)}

def linear_function(server,x_dtype,w_dtype,m,k,n,tag=0):
    output = jax.ShapeDtypeStruct((m,n),jnp.bfloat16)
    saved = (output,jax.ShapeDtypeStruct((m,k),jnp.uint8),jax.ShapeDtypeStruct((m,k),jnp.float32),
             jax.ShapeDtypeStruct((n,k),jnp.uint8),jax.ShapeDtypeStruct((n,k),jnp.float32))
    def host_forward(x,w):
        # Keep this callback's closure intact: the trace planner authenticates tag.
        with gradual_rne():
            y,qx,qw=server.forward(x,w,tag=tag)
            return (y.astype(ml_dtypes.bfloat16),qx["codes"],qx["scales"],qw["codes"],qw["scales"])
    @jax.custom_vjp
    def operation(x,w):
        return jax.pure_callback(lambda a,b:host_forward(a,b)[0],output,x,w,vmap_method="sequential")
    def forward(x,w):
        y,xc,xs,wc,ws=jax.pure_callback(host_forward,saved,x,w,vmap_method="sequential")
        return y,(xc,xs,wc,ws)
    def backward(res,dy):
        xc,xs,wc,ws=res
        def host_backward(d,xc,xs,wc,ws):
            # Enclose conversions as well as GEMM arithmetic on the callback thread.
            with gradual_rne():
                dx,dw=server.backward(d,_q(xc,xs),_q(wc,ws),tag=tag)
                return dx.astype(x_dtype),dw.astype(w_dtype)
        return jax.pure_callback(host_backward,
            (jax.ShapeDtypeStruct((m,k),x_dtype),jax.ShapeDtypeStruct((n,k),w_dtype)),
            dy,xc,xs,wc,ws,vmap_method="sequential")
    operation.defvjp(forward,backward)
    return operation

class DeepSeekDot(eqx.Module):
    server: object = eqx.field(static=True)
    projection: int = eqx.field(static=True,default=0)
    def __call__(self,lhs,rhs,dimension_numbers,precision=None,preferred_element_type=None,**kwargs):
        del precision,preferred_element_type,kwargs
        (lc,rc),(lb,rb)=dimension_numbers
        if lb or rb or len(lc) != len(rc):
            raise ValueError("profile requires unbatched projection dot inside the model's layer map")
        lf=tuple(i for i in range(lhs.ndim) if i not in lc)
        rf=tuple(i for i in range(rhs.ndim) if i not in rc)
        m,k,n=math.prod(lhs.shape[i] for i in lf),math.prod(lhs.shape[i] for i in lc),math.prod(rhs.shape[i] for i in rf)
        if k != math.prod(rhs.shape[i] for i in rc):
            raise ValueError("projection contraction shape mismatch")
        x=jnp.transpose(lhs,lf+tuple(lc)).reshape(m,k)
        w=jnp.transpose(rhs,rf+tuple(rc)).reshape(n,k)
        if w.dtype != jnp.float32:
            raise ValueError("projection masters must reach custom VJP as FP32")
        y=linear_function(self.server,x.dtype,w.dtype,m,k,n,tag=self.projection)(x,w)
        return y.reshape(tuple(lhs.shape[i] for i in lf)+tuple(rhs.shape[i] for i in rf))

class DeepSeekLinear(Linear):
    """Keep BF16 activations after Haliax's einsum dtype promotion.

    FP32 master operands let the custom VJP return FP32 dW. Haliax otherwise
    widens the BF16 callback result to FP32 because of those FP32 operands.
    The explicit named-output cast preserves the selected downstream BF16 path.
    """
    def __call__(self,inputs,*,key=None):
        return super().__call__(inputs,key=key).astype(jnp.bfloat16)

def build_model(server):
    cfg=dataclasses.replace(original.model_config(),max_seq_len=SEQUENCE_LENGTH)
    model=cfg.build(hax.Axis("vocab",8),key=jax.random.PRNGKey(original.INITIALIZATION_SEED))
    replaced=[]
    def replace(value):
        if isinstance(value,Linear):
            out=value.Out if isinstance(value.Out,tuple) else (value.Out,)
            if any(axis.name == "vocab" for axis in out):
                return value
            replaced.append(value)
            return DeepSeekLinear(weight=value.weight,bias=value.bias,In=value.In,Out=value.Out,
                                  dot_general=DeepSeekDot(server,len(replaced)-1),_reparam_cls=value._reparam_cls)
        return value
    model=jax.tree_util.tree_map(replace,model,is_leaf=lambda v:isinstance(v,Linear))
    if len(replaced) != 7:
        raise ValueError(f"expected7 FP8 projections, found{len(replaced)}")
    return model

def compute_model(master):
    compute=jmp.get_policy(original.COMPUTE_POLICY).cast_to_compute(master)
    def restore(c,m):
        if isinstance(m,Linear) and isinstance(m.dot_general,DeepSeekDot):
            return dataclasses.replace(c,weight=m.weight)
        return c
    return jax.tree_util.tree_map(restore,compute,master,is_leaf=lambda v:isinstance(v,Linear))

def example(tokens):
    if len(tokens)!=SEQUENCE_LENGTH or any(type(t) is not int or not 0<=t<8 for t in tokens):
        raise ValueError("expected eight three-bit token IDs")
    axes=(hax.Axis("batch",1),hax.Axis("position",SEQUENCE_LENGTH))
    return LmExample(tokens=hax.named(jnp.asarray([tokens],dtype=jnp.int32),axes),
                     loss_weight=hax.named(jnp.asarray([[1]*(SEQUENCE_LENGTH-1)+[0]],dtype=jnp.float32),axes),
                     attn_mask=AttentionMask.causal())

def parameter_layout(model):
    leaves,tree=jax.tree_util.tree_flatten(model)
    paths=jax.tree_util.tree_flatten_with_path(model)[0]
    if not all(eqx.is_array(v) and v.dtype == jnp.float32 for v in leaves):
        raise ValueError("unexpected master tree")
    rows=[];offset=0
    for (path,value) in paths:
        name=jax.tree_util.keystr(path)
        rows.append({"name":name,"shape":list(value.shape),"offset":offset,"words":value.size})
        offset+=value.size
    if offset!=792 or len(rows)!=12:
        raise ValueError("unexpected tiny model layout")
    return leaves,tree,rows

def decay_mask(layout):
    # Match the existing registered Marin tiny mask: embeddings and RMS gains excluded.
    parts=[]
    for row in layout:
        name=row["name"]
        decay=not ("embeddings" in name or "norm" in name)
        parts.extend([decay]*row["words"])
    if sum(parts)!=704:
        raise ValueError(f"wrong Marin weight-decay mask: {sum(parts)}")
    return np.asarray(parts,dtype=np.bool_)

@callback_arithmetic
def adamw_host(w,g,m,v,count,lr,mask):
    # Source reads widen exactly. In particular norm<1 must retain a source
    # subnormal gradient; FTZ belongs to the declared arithmetic results.
    w,g,m,v=map(lambda a:np.asarray(a,dtype=np.float32).reshape(-1),(w,g,m,v))
    if not all(np.isfinite(a).all() for a in (w,g,m,v)):
        raise ValueError('nonfinite AdamW source')
    acc=np.float32(0)
    for value in g:
        acc=np.float32(fma(value,value,acc))
    norm=f32(np.sqrt(acc)).item()
    clipped=g if norm<1 else f32(g/np.float32(norm))
    beta1,beta2=np.float32(.9),np.float32(.95)
    mnext=f32(f32(beta1*m)+f32(f32(np.float32(1)-beta1)*clipped))
    vnext=f32(f32(beta2*v)+f32(f32(np.float32(1)-beta2)*f32(clipped*clipped)))
    step=int(count)+1
    # Repeated RNE32 products, rather than an unspecified host pow implementation.
    p1,p2=np.float32(1),np.float32(1)
    for _ in range(step):
        p1,p2=f32(p1*beta1),f32(p2*beta2)
    mh=f32(mnext/f32(np.float32(1)-p1))
    vh=f32(vnext/f32(np.float32(1)-p2))
    direction=f32(mh/f32(f32(np.sqrt(vh))+np.float32(1e-8)))
    direction=f32(direction+np.where(mask,f32(w*np.float32(.1)),np.float32(0)))
    rate=np.float32(lr)
    updated=np.asarray([fma(-rate,d,old) for d,old in zip(direction,w)],dtype=np.float32)
    updates=f32(-rate*direction)
    return (updated,mnext.astype(np.float32),vnext.astype(np.float32),updates,
            np.asarray(norm,dtype=np.float32),np.asarray(clipped,dtype=np.float32))

def build_step(model):
    _,tree,layout=parameter_layout(model)
    mask=decay_mask(layout)
    def loss(master,batch,key):
        return compute_model(master).compute_next_token_loss(batch,key=key,logsumexp_weight=0.0,
                    loss_dtype=jnp.float32,logit_soft_cap=None).scalar()
    vg=eqx.filter_value_and_grad(loss)
    specs=(jax.ShapeDtypeStruct((792,),jnp.float32),jax.ShapeDtypeStruct((792,),jnp.float32),
           jax.ShapeDtypeStruct((792,),jnp.float32),jax.ShapeDtypeStruct((792,),jnp.float32),
           jax.ShapeDtypeStruct((),jnp.float32),jax.ShapeDtypeStruct((792,),jnp.float32))
    def step(master,m,v,counters,batch,key,lr):
        loss_key,next_key=jax.random.split(key)
        scalar_loss,grads=vg(master,batch,loss_key)
        params=jax.tree_util.tree_leaves(master)
        flatw=jnp.concatenate([x.reshape(-1) for x in params])
        flatg=jnp.concatenate([x.reshape(-1) for x in jax.tree_util.tree_leaves(grads)])
        nw,nm,nv,updates,norm,clipped=jax.pure_callback(
            lambda w,g,m,v,c,rate:adamw_host(w,g,m,v,c,rate,mask),specs,
            flatw,flatg,m,v,counters[0],lr,vmap_method="sequential")
        next_model=jax.tree_util.tree_unflatten(tree,[nw[r["offset"]:r["offset"]+r["words"]].reshape(r["shape"]) for r in layout])
        return scalar_loss,flatg,next_model,nm,nv,counters+jnp.int32(1),updates,next_key,norm,clipped
    return step,layout
