"""Declared online E4M3FN quantization and actual bounded Rust Ozaki calls.

Arithmetic is explicit binary32 with FTZ after declared FP32 operations. The
server independently checks its field result against exact signed integers.
This module constructs witnesses; none of its diagnostics is a proof receipt.
"""
from __future__ import annotations
import json
import hashlib
import pathlib
import subprocess
import threading
import numpy as np
from .callback_fp import callback_arithmetic

TILE = 128
MIN_NORMAL = np.float32(2.0 ** -126)

def f32(value):
    out = np.asarray(value, dtype=np.float32)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite FP32 value outside registered profile")
    return np.where(np.abs(out) < MIN_NORMAL, np.copysign(np.float32(0), out), out).astype(np.float32)

def bf16(value):
    x = np.asarray(value,dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite BF16 source")
    bits = x.view(np.uint32)
    rounded = ((bits + np.uint32(0x7fff) + ((bits >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xffff0000)).view(np.float32)
    return f32(rounded)

def code_units(code):
    c = np.asarray(code, dtype=np.uint8)
    e, m = (c >> 3) & 15, c & 7
    if np.any((e == 15) & (m == 7)):
        raise ValueError("nonfinite E4M3FN code")
    mag = np.where(e == 0, m.astype(np.int64), (8 + m.astype(np.int64)) << np.maximum(e.astype(np.int64)-1,0))
    return np.where(c & 128, -mag, mag)

_POS_CODES = np.arange(127, dtype=np.uint8)
_POS_VALUES = (code_units(_POS_CODES).astype(np.float32) / np.float32(512)).astype(np.float32)

def encode_e4(value):
    x = f32(value)
    mag = np.minimum(np.abs(x),np.float32(448))
    hi = np.searchsorted(_POS_VALUES,mag,side="left").clip(0,126)
    lo = np.maximum(hi-1,0)
    dl, dh = mag-_POS_VALUES[lo],_POS_VALUES[hi]-mag
    pick_hi = (dh < dl) | ((dh == dl) & ((hi & 1) == 0))
    code = np.where(pick_hi,hi,lo).astype(np.uint8)
    return code | np.where(np.signbit(x),128,0).astype(np.uint8)

def decode_e4(code):
    c = np.asarray(code,dtype=np.uint8)
    x = code_units(c).astype(np.float32)/np.float32(512)
    return np.where(x == 0,np.copysign(x,np.where(c & 128,-1.0,1.0)),x).astype(np.float32)

@callback_arithmetic
def quantize(value, *, weights=False):
    # Reading a source word is exact. Only the declared arithmetic operations
    # flush subnormal results; amax must still see a nonzero source subnormal.
    x = np.asarray(value,dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite quantization source")
    if x.ndim != 2 or min(x.shape) < 1:
        raise ValueError("quantization requires a nonempty matrix")
    codes = np.empty(x.shape,dtype=np.uint8)
    scales = np.empty(x.shape,dtype=np.float32)
    groups = []
    row_tile = TILE if weights else 1
    for r in range(0,x.shape[0],row_tile):
        for k in range(0,x.shape[1],TILE):
            sl = (slice(r,min(r+row_tile,x.shape[0])),slice(k,min(k+TILE,x.shape[1])))
            amax = np.max(np.abs(x[sl]))
            scale = np.float32(1) if amax == 0 else np.maximum(f32(amax/np.float32(448)),MIN_NORMAL)
            # Divide only valid entries; scale convention is a multiplier at dequantization.
            codes[sl] = encode_e4(f32(x[sl]/scale))
            scales[sl] = scale
            groups.append({"row":r,"column":k,"shape":list(x[sl].shape),
                           "amax_word":int(np.asarray(amax).view(np.uint32)),
                           "scale_word":int(np.asarray(scale,dtype=np.float32).view(np.uint32))})
    return {"codes":codes,"scales":scales,"groups":groups,"weights":weights}

@callback_arithmetic
def dequantize(q):
    return f32(decode_e4(q["codes"])*q["scales"])

def exact_grid_rne32(numerator):
    """Independent integer oracle for S*2^-18 in the admitted E4 dot domain."""
    value=int(numerator)
    if value==0: return 0
    sign=0x80000000 if value<0 else 0
    magnitude=abs(value);bits=magnitude.bit_length();exponent=bits-1-18
    if not -126<=exponent<=127: raise ValueError('raw dot outside normal FP32 domain')
    if bits>24:
        shift=bits-24;kept=magnitude>>shift;remainder=magnitude- (kept<<shift);half=1<<(shift-1)
        kept+=remainder>half or (remainder==half and kept&1)
    else: kept=magnitude<<(24-bits)
    if kept==1<<24: kept>>=1;exponent+=1
    return sign|((exponent+127)<<23)|(kept&0x7fffff)

class OzakiServer:
    """Single shared process; a lock protects requests across compiled callbacks."""
    def __init__(self, binary):
        path = pathlib.Path(binary).resolve(strict=True)
        self.binary_path=str(path)
        h=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
        self.binary_sha256=h.hexdigest()
        self.process = subprocess.Popen([str(path)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                        stderr=None,text=True,bufsize=1)
        self.lock = threading.Lock()
        self.calls = 0
        self.trace = []
        self.projection_events = []
        self._forward_sources = {}

    def close(self):
        try:
            if self.process.stdin and not self.process.stdin.closed:
                self.process.stdin.close()
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill();self.process.wait()
            raise RuntimeError('Ozaki service failed to close') from None
        finally:
            if self.process.stdout:
                self.process.stdout.close()

    def raw_dot(self,a,b):
        a,b = np.asarray(a,dtype=np.uint8),np.asarray(b,dtype=np.uint8)
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
            raise ValueError("incompatible Ozaki matrices")
        request = {"m":a.shape[0],"k":a.shape[1],"n":b.shape[1],
                   "a_codes":a.reshape(-1).tolist(),"b_codes":b.reshape(-1).tolist()}
        with self.lock:
            self.process.stdin.write(json.dumps(request,separators=(",",":"))+"\n")
            self.process.stdin.flush()
            line=self.process.stdout.readline()
            if not line:
                raise RuntimeError("Ozaki service terminated")
            result=json.loads(line)
            if "error" in result:
                raise ValueError(result["error"])
            # An independently computed exact integer oracle authenticates diagnostics,
            # while the cryptographic relation is established by the proof stream.
            oracle=code_units(a).astype(object) @ code_units(b).astype(object)
            if [str(int(v)) for v in oracle.reshape(-1)] != result["exact"]:
                raise ValueError("independent exact oracle mismatch")
            if [exact_grid_rne32(v) for v in oracle.reshape(-1)] != result['raw_words']:
                raise ValueError('independent integer RNE32 oracle mismatch')
            words=np.asarray(result["raw_words"],dtype=np.uint32)
            self.calls += 1
            self.trace.append({"request":request,"result":result})
            return words.view(np.float32).reshape(a.shape[0],b.shape[1])

    @callback_arithmetic
    def gemm(self,qa,qb):
        """A and B are quantized in row-wise contraction orientation; B is NxK."""
        ac,bc=qa["codes"],qb["codes"]
        if ac.shape[1] != bc.shape[1]:
            raise ValueError("GEMM contraction mismatch")
        out=np.zeros((ac.shape[0],bc.shape[0]),dtype=np.float32)
        # Bound each actual matrix call to128 rows/columns as well as K.
        for r in range(0,ac.shape[0],TILE):
            for n in range(0,bc.shape[0],TILE):
                target=(slice(r,r+TILE),slice(n,n+TILE))
                acc=out[target]
                for k in range(0,ac.shape[1],TILE):
                    raw=self.raw_dot(ac[r:r+TILE,k:k+TILE],bc[n:n+TILE,k:k+TILE].T)
                    sa=qa["scales"][r:r+TILE,k][:,None]
                    sb=qb["scales"][n:n+TILE,k][None,:]
                    partial=f32(f32(raw*sa)*sb)
                    acc=f32(acc+partial)
                out[target]=acc
        return out

    @staticmethod
    def _cache_key(tag,qx,qw):
        h=hashlib.sha256(str(tag).encode())
        for q in (qx,qw):
            h.update(q['codes'].tobytes());h.update(q['scales'].tobytes())
        return h.hexdigest()

    @callback_arithmetic
    def forward(self,x,w,tag=0):
        qx,qw=quantize(bf16(x)),quantize(bf16(w),weights=True)
        y=bf16(self.gemm(qx,qw))
        self._forward_sources[self._cache_key(tag,qx,qw)]=(np.asarray(x,dtype=np.float32).copy(),np.asarray(w,dtype=np.float32).copy(),y.copy())
        return y,qx,qw

    @callback_arithmetic
    def backward(self,dy,qx,qw,tag=0):
        d=bf16(dy)
        # Cached FP8 values are dequantized before changing grouping/orientation.
        saved_x=dequantize(qx)
        qd=quantize(d)
        wt={"codes":qw["codes"].T,"scales":qw["scales"].T,"groups":[],"weights":True}
        dx=bf16(self.gemm(qd,wt))
        dw=self.gemm(quantize(d.T),quantize(saved_x.T))
        source=self._forward_sources.get(self._cache_key(tag,qx,qw))
        if source is not None:
            x,w,y=source
            words=lambda a:np.asarray(a,dtype=np.float32).reshape(-1).view(np.uint32).tolist()
            self.projection_events.append({'component':'online-e4-projection-v1','projection':tag,
                'shape':[x.shape[0],w.shape[0],x.shape[1]],'x':words(x),'w':words(w),'d':words(dy),
                'outputs':words(y)+words(dx)+words(dw)})
        return dx,dw
