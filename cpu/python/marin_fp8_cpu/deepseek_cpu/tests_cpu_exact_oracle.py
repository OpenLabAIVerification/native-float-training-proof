"""Test-only finite binary32/E4 oracle: integer/Fraction arithmetic only.

This module imports no production numerical implementation, NumPy, JAX,
ml_dtypes, or Rust helper. Results are raw words, including signed zeros.
"""
from bisect import bisect_left
from fractions import Fraction
from functools import lru_cache

SIGN = 1 << 31
ONE = 0x3f800000
MIN_NORMAL = 0x00800000


def checked_word(raw):
    if type(raw) is not int or not 0 <= raw < (1 << 32) or raw & 0x7f800000 == 0x7f800000:
        raise ValueError("finite binary32 word required")
    return raw


@lru_cache(maxsize=65536)
def exact(raw):
    checked_word(raw)
    exponent, fraction = (raw >> 23) & 255, raw & 0x7fffff
    mantissa = fraction if exponent == 0 else fraction + (1 << 23)
    shift = -149 if exponent == 0 else exponent - 150
    value = Fraction(mantissa << shift, 1) if shift >= 0 else Fraction(mantissa, 1 << -shift)
    return -value if raw & SIGN else value


def power2(exponent):
    return Fraction(1 << exponent, 1) if exponent >= 0 else Fraction(1, 1 << -exponent)


def nearest_integer(value):
    q, r = divmod(value.numerator, value.denominator)
    return q + int(2*r > value.denominator or (2*r == value.denominator and q & 1))


def rne(value, negative_zero=False):
    value = Fraction(value)
    sign = SIGN if value < 0 or (not value and negative_zero) else 0
    value = abs(value)
    if not value:
        return sign
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if value < power2(exponent):
        exponent -= 1
    if exponent < -126:
        return sign | nearest_integer(value / power2(-149))
    mantissa = nearest_integer(value / power2(exponent - 23))
    if mantissa == 1 << 24:
        mantissa >>= 1
        exponent += 1
    if exponent > 127:
        raise ValueError("finite oracle result overflow")
    return sign | ((exponent + 127) << 23) | (mantissa & 0x7fffff)


def flush(raw):
    checked_word(raw)
    return raw & SIGN if raw & 0x7f800000 == 0 else raw


def bf16(raw, result_flush=True):
    checked_word(raw)
    high, low = raw >> 16, raw & 0xffff
    up = low > 0x8000 or (low == 0x8000 and high & 1)
    rounded = (high + int(up)) << 16
    checked_word(rounded)
    return flush(rounded) if result_flush else rounded


def add(a, b, result_flush=True):
    result = rne(exact(a) + exact(b), a == b == SIGN)
    return flush(result) if result_flush else result


def sub(a, b, result_flush=True):
    return add(a, checked_word(b) ^ SIGN, result_flush)


def mul(a, b, result_flush=True):
    result = rne(exact(a) * exact(b), bool((a ^ b) & SIGN))
    return flush(result) if result_flush else result


def div(a, b, result_flush=True):
    if not exact(b):
        raise ValueError("division by zero outside admitted domain")
    result = rne(exact(a) / exact(b), bool((a ^ b) & SIGN))
    return flush(result) if result_flush else result


def fma(a, b, c, result_flush=True):
    product = exact(a) * exact(b)
    total = product + exact(c)
    # Under RNE exact nonzero cancellation yields +0. Equal negative zero
    # product/addend signs alone yield -0.
    negative_zero = not product and not exact(c) and bool((a ^ b) & SIGN) and bool(c & SIGN)
    result = rne(total, negative_zero)
    return flush(result) if result_flush else result


@lru_cache(maxsize=8192)
def sqrt_word(raw, result_flush=True):
    value = exact(raw)
    if value < 0:
        raise ValueError("negative square root outside admitted domain")
    if not value:
        return raw & SIGN
    low, high = 0, 0x7f7fffff
    while low < high:
        middle = (low + high + 1) // 2
        if exact(middle) ** 2 <= value:
            low = middle
        else:
            high = middle - 1
    if exact(low) ** 2 == value:
        result = low
    else:
        halfway = (exact(low) + exact(low + 1)) / 2
        result = low + int(value > halfway ** 2 or (value == halfway ** 2 and low & 1))
    return flush(result) if result_flush else result


def e4_units(code):
    if type(code) is not int or not 0 <= code <= 255 or code & 127 == 127:
        raise ValueError("finite E4M3FN code required")
    exponent, fraction = (code >> 3) & 15, code & 7
    units = fraction if exponent == 0 else (8 + fraction) << (exponent - 1)
    return -units if code & 128 else units


E4_POSITIVE = tuple(Fraction(e4_units(code), 512) for code in range(127))


def e4_encode(raw):
    value = abs(exact(raw))
    upper = min(bisect_left(E4_POSITIVE, value), 126)
    lower = max(0, upper - 1)
    dl, du = abs(value-E4_POSITIVE[lower]), abs(value-E4_POSITIVE[upper])
    code = upper if du < dl or (du == dl and upper % 2 == 0) else lower
    return code | (128 if raw & SIGN else 0)


def e4_word(code):
    return rne(Fraction(e4_units(code), 512), bool(code & 128))


def quantize(words, rows, cols, weights=False):
    if len(words) != rows*cols or rows <= 0 or cols <= 0:
        raise ValueError("oracle matrix shape")
    words = [checked_word(w) for w in words]
    codes, scales = [0]*len(words), [0]*len(words)
    groups = []
    row_tile = 128 if weights else 1
    for row in range(0, rows, row_tile):
        for column in range(0, cols, 128):
            indexes = [r*cols+c for r in range(row, min(rows, row+row_tile))
                       for c in range(column, min(cols, column+128))]
            maximum = max(words[i] & ~SIGN for i in indexes)
            raw_scale = rne(exact(maximum) / 448)
            scale = ONE if maximum == 0 else max(flush(raw_scale), MIN_NORMAL)
            for i in indexes:
                normalized = div(words[i], scale)
                codes[i], scales[i] = e4_encode(normalized), scale
            groups.append({"indexes":indexes,"amax":maximum,"scale_rne32":raw_scale,"scale":scale})
    return {"rows":rows,"cols":cols,"codes":codes,"scales":scales,"groups":groups}


def transpose(words, rows, cols):
    if len(words) != rows*cols:
        raise ValueError("oracle transpose shape")
    return [words[row*cols+column] for column in range(cols) for row in range(rows)]


def transpose_quantized(q):
    return {"rows":q['cols'],"cols":q['rows'],
            "codes":transpose(q['codes'],q['rows'],q['cols']),
            "scales":transpose(q['scales'],q['rows'],q['cols'])}


def gemm(a, b, bf16_output=False):
    if a['cols'] != b['cols']:
        raise ValueError("oracle contraction shape")
    output = []
    for row in range(a['rows']):
        for column in range(b['rows']):
            accumulator = 0
            for begin in range(0, a['cols'], 128):
                end = min(a['cols'], begin+128)
                integer = sum(e4_units(a['codes'][row*a['cols']+k]) *
                              e4_units(b['codes'][column*b['cols']+k])
                              for k in range(begin, end))
                if abs(integer) >= 1 << 43:
                    raise ValueError("oracle signed dot bound")
                raw = rne(Fraction(integer, 1 << 18))
                partial = mul(mul(raw,a['scales'][row*a['cols']+begin]),
                              b['scales'][column*b['cols']+begin])
                accumulator = add(accumulator, partial)
            output.append(bf16(accumulator) if bf16_output else accumulator)
    return output


def projection(shape, x, w, incoming):
    m,n,k = shape
    if m != 8 or (n,k) not in ((8,8),(16,8),(8,16)):
        raise ValueError("expected actual tiny792 S8 projection geometry")
    if len(x) != m*k or len(w) != n*k or len(incoming) != m*n:
        raise ValueError("oracle projection source length")
    x, w, incoming = [[bf16(v) for v in group] for group in (x,w,incoming)]
    qx, qw = quantize(x,m,k), quantize(w,n,k,weights=True)
    forward = gemm(qx,qw,True)
    qd = quantize(incoming,m,n)
    dx = gemm(qd,transpose_quantized(qw),True)
    saved_x = [mul(e4_word(c),s) for c,s in zip(qx['codes'],qx['scales'])]
    qdt = quantize(transpose(incoming,m,n),n,m)
    qxt = quantize(transpose(saved_x,m,k),k,m)
    dw = gemm(qdt,qxt)
    return {"forward":forward,"dX":dx,"dW":dw}


def optimizer(weights, gradients, oldm, oldv, count, lr, decay):
    size = len(weights)
    if not all(len(v)==size for v in (gradients,oldm,oldv,decay)) or count not in (0,1):
        raise ValueError("oracle optimizer sources")
    for array in (weights,gradients,oldm,oldv):
        for raw in array:
            checked_word(raw)
    checked_word(lr)
    accumulator = 0
    for g in gradients:
        accumulator = fma(g,g,accumulator)
    norm = sqrt_word(accumulator)
    clipped = list(gradients) if exact(norm)<1 else [div(g,norm) for g in gradients]
    b1,b2,epsilon,weight_decay = 0x3f666666,0x3f733333,0x322bcc77,0x3dcccccd
    c1,c2 = sub(ONE,b1),sub(ONE,b2)
    newm = [add(mul(b1,m),mul(c1,g)) for m,g in zip(oldm,clipped)]
    newv = [add(mul(b2,v),mul(c2,mul(g,g))) for v,g in zip(oldv,clipped)]
    p1=p2=ONE
    for _ in range(count+1):
        p1,p2=mul(p1,b1),mul(p2,b2)
    d1,d2=sub(ONE,p1),sub(ONE,p2)
    directions=[]
    for w,m,v,d in zip(weights,newm,newv,decay):
        mean,variance = div(m,d1),div(v,d2)
        direction = div(mean,add(sqrt_word(variance),epsilon))
        direction = add(direction,mul(w,weight_decay) if d else 0)
        directions.append(direction)
    negative_rate=lr^SIGN
    updated = [fma(negative_rate,d,w) for w,d in zip(weights,directions)]
    updates = [mul(negative_rate,d) for d in directions]
    return {"masters":updated,"m":newm,"v":newv,"updates":updates,
            "norm":[norm],"clipped_gradients":clipped}


# Public oracle self-checks are collected by ordinary unittest discovery.
import unittest
import sys
try:
    from . import tests_cpu_native_oracle as n
except ImportError:
    import tests_cpu_native_oracle as n
o=sys.modules[__name__]

class ExactOracleTests(unittest.TestCase):
    def test_raw_scalar_rounding_signed_zero_and_fma(self):
        self.assertEqual(o.mul(0x3f7fffff,0x00800000,False),0x00800000)
        self.assertEqual(o.div(0x04800000,0x43e00000,False),0x00492492)
        self.assertEqual(o.add(o.SIGN,o.SIGN),o.SIGN)
        self.assertEqual(o.mul(o.SIGN,o.ONE),o.SIGN)
        self.assertEqual(o.add(0x3f800000,0xbf800000),0)
        self.assertEqual(o.fma(0x3f800001,0x3f7ffffe,0xbf800000),0xa8800000)
        self.assertEqual(o.add(o.mul(0x3f800001,0x3f7ffffe),0xbf800000),0)

    def test_independent_bf16_and_sqrt_edges(self):
        self.assertEqual(o.bf16(0x007fffff),0x00800000)
        self.assertEqual(o.bf16(0x807fffff),0x80800000)
        self.assertEqual(o.bf16(1),0)
        self.assertEqual(o.sqrt_word(o.rne(4)),o.rne(2))
        self.assertEqual(o.sqrt_word(o.SIGN),o.SIGN)
        self.assertEqual(o.rne(Fraction(1,1<<149)),1)

    def test_every_finite_E4_code_and_midpoints(self):
        for code in range(256):
            if code&127==127:continue
            self.assertEqual(o.e4_encode(o.e4_word(code)),code)
        for lower in range(126):
            midpoint=(o.E4_POSITIVE[lower]+o.E4_POSITIVE[lower+1])/2
            expected=lower+(lower&1)
            self.assertEqual(o.e4_encode(o.rne(midpoint)),expected)
            self.assertEqual(o.e4_encode(o.rne(-midpoint)),expected|128)

    def test_quantization_and_scalar_product_known_words(self):
        q=o.quantize([0,o.SIGN],1,2)
        self.assertEqual(q['codes'],[0,128]);self.assertEqual(q['scales'],[o.ONE,o.ONE])
        q=o.quantize([0x04800000],1,1)
        self.assertEqual(q['groups'][0]['scale_rne32'],0x00492492)
        self.assertEqual(q['scales'],[0x00800000])
        a=o.quantize([o.rne(2)],1,1);b=o.quantize([o.rne(3)],1,1,True)
        self.assertEqual(o.gemm(a,b,True),[o.rne(6)])

    def test_all_actual_projection_geometries_with_zero_data(self):
        for shape in ((8,8,8),(8,16,8),(8,8,16)):
            m,n,k=shape
            result=o.projection(shape,[0]*(m*k),[0]*(n*k),[0]*(m*n))
            self.assertEqual(result,{'forward':[0]*(m*n),'dX':[0]*(m*k),'dW':[0]*(n*k)})

    def test_optimizer_preserves_clipped_source_subnormals(self):
        result=o.optimizer([o.ONE,o.rne(-2)],[1,0x80000001],[0,0],[0,0],0,0x3a1d4952,[False,False])
        self.assertEqual(result['norm'],[0])
        self.assertEqual(result['clipped_gradients'],[1,0x80000001])
        self.assertEqual(result['masters'],[o.ONE,o.rne(-2)])
        self.assertEqual(result['m'],[0,0])
        self.assertEqual(result['v'],[0,0])

    def test_optimizer_existing_low_bit_regression(self):
        result=o.optimizer([o.ONE,o.rne(-2)],[0x3e000000,0xbe800000],[0,0],[0,0],0,0x3a1d4952,[False,False])
        self.assertEqual(result['m'],[0x3c4cccd0,0xbcccccd0])
        self.assertEqual(result['v'],[0x3a4cccd0,0x3b4cccd0])
        self.assertEqual(result['updates'],[0xba1d4951,0x3a1d4952])
        self.assertEqual(result['masters'],[0x3f7fd8ae,0xbfffec57])

    def test_native_known_simple_controls(self):
        self.assertEqual(n.exp_word(0),o.ONE)
        self.assertEqual(n.log_word(o.ONE),0)
        self.assertEqual(n.native_dot([0]*64,[0]*64),[0]*64)
        hidden=n.mlp([0]*128,[o.rne(2)]*128,[o.ONE]*128)
        self.assertEqual(hidden['sigmoid'],[o.rne(Fraction(1,2))]*128)
        self.assertEqual(hidden['gate_gradient'],[o.ONE]*128)
        self.assertEqual(hidden['up_gradient'],[0]*128)

    def test_native_scatter_keeps_each_BF16_rounding(self):
        incoming=[0]*64
        for row in range(8):incoming[row*8]=o.rne(256 if row==0 else 1)
        result=n.embedding([0]*8,[o.ONE]*64,incoming)
        self.assertEqual(result['gradients'][0],o.rne(256))
        self.assertNotEqual(result['gradients'][0],o.bf16(o.rne(263)))
        self.assertTrue(all(v==0 for v in result['gradients'][8:]))

    def test_native_RoPE_identity_sign_and_zero_norm_VJP(self):
        q=[o.ONE]*64;q[0]=o.SIGN
        result=n.rope(q,q,[0]*64,[0]*64)
        self.assertEqual(result['q_rot'][0],o.SIGN)
        self.assertEqual(result['q_rot'][1:8],q[1:8])
        self.assertTrue(all(v&~o.SIGN==0 for v in result['dq']+result['dk']))
        result=n.norm_backward([o.ONE]*64,[o.ONE]*8,[0]*64)
        self.assertTrue(all(v==0 for v in result['rms_dx']+result['dgain']))

    def test_optimizer_clipping_threshold_branches(self):
        for g,norm,expected in [([o.rne(3),o.rne(4)],o.rne(5),[0x3f19999a,0x3f4ccccd]),
                                ([o.ONE,0],o.ONE,[o.ONE,0]),
                                ([o.rne(Fraction(1,2)),0],o.rne(Fraction(1,2)),[o.rne(Fraction(1,2)),0])]:
            result=o.optimizer([0,0],g,[0,0],[0,0],1,0x3a1d4952,[False,True])
            self.assertEqual(result['norm'],[norm]);self.assertEqual(result['clipped_gradients'],expected)

    def test_nonfinite_and_out_of_domain_inputs_are_rejected(self):
        for raw in [0x7f800000,0xff800000,0x7fc00000]:
            with self.assertRaises(ValueError):o.exact(raw)
        for code in [127,255]:
            with self.assertRaises(ValueError):o.e4_units(code)
        with self.assertRaises(ValueError):o.div(o.ONE,0)
        with self.assertRaises(ValueError):o.sqrt_word(0xbf800000)
        with self.assertRaises(ValueError):o.optimizer([0],[0],[0],[0],2,o.ONE,[False])

    def test_native_window_scan_distinguishes_exact_minimum_normal(self):
        with n.rounding_window_scan() as scan:
            n.nmul(0x3f7fffff,0x00800000)
            n.nmul(0xbf7fffff,0x00800000)
            n.nmul(o.ONE,0x00800000)
            n.ndiv(0x00ffffff,0x40000000)
            n.nfma(0x3f7fffff,0x00800000,0)
        self.assertEqual(scan['Mul']['operations'],3)
        self.assertEqual(scan['Mul']['candidate_window_hits'],2)
        self.assertEqual(scan['Mul']['positive_hits'],1)
        self.assertEqual(scan['Mul']['negative_hits'],1)
        self.assertEqual(scan['Div']['candidate_window_hits'],1)
        self.assertEqual(scan['Fma']['candidate_window_hits'],1)
