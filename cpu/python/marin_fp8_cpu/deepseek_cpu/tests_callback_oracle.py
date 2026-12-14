"""Exact rational oracles and public canaries for callback regressions.

Expected FP32 words are computed with integer/Fraction arithmetic, independently
of NumPy arithmetic, callback execution and the production conversion helpers.
"""

from fractions import Fraction

def hx(x):
    return f'{int(x):08x}'

def exact(x):
    sign, exponent, fraction = x >> 31, (x >> 23) & 255, x & 0x7fffff
    if exponent == 255:
        raise ValueError('finite public oracle only')
    mantissa = fraction if exponent == 0 else fraction + (1 << 23)
    power = -149 if exponent == 0 else exponent - 150
    out = Fraction(mantissa << power, 1) if power >= 0 else Fraction(mantissa, 1 << -power)
    return -out if sign else out

def nearest_integer(x):
    quotient, remainder = divmod(x.numerator, x.denominator)
    doubled = 2 * remainder
    return quotient + int(doubled > x.denominator or (doubled == x.denominator and quotient & 1))

def power2(exponent):
    return Fraction(1 << exponent, 1) if exponent >= 0 else Fraction(1, 1 << -exponent)

def rne(x, negative_zero=False):
    sign = 0x80000000 if x < 0 or (x == 0 and negative_zero) else 0
    magnitude = abs(x)
    if not magnitude:
        return sign
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if magnitude < power2(exponent):
        exponent -= 1
    if exponent < -126:
        mantissa = nearest_integer(magnitude / power2(-149))
        return sign | mantissa
    mantissa = nearest_integer(magnitude / power2(exponent - 23))
    if mantissa == 1 << 24:
        exponent += 1
        mantissa >>= 1
    if exponent > 127:
        return sign | 0x7f800000
    return sign | ((exponent + 127) << 23) | (mantissa & 0x7fffff)

def rne_sqrt(x):
    assert x >= 0
    lo, hi = 0, 0x7f7fffff
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if exact(mid) ** 2 <= x:
            lo = mid
        else:
            hi = mid - 1
    if exact(lo) ** 2 == x:
        return lo
    midpoint = (exact(lo) + exact(lo + 1)) / 2
    return lo + int(x > midpoint ** 2 or (x == midpoint ** 2 and lo & 1))

def flush(x):
    return x & 0x80000000 if x & 0x7f800000 == 0 else x

CASES = [
    ('normal-product', 'mul', 0x3f400000, 0x3f000000, 0),
    ('normal-cancellation', 'add', 0x3f800000, 0xbf800000, 0),
    ('negative-zero-product', 'mul', 0x80000000, 0x3f800000, 0),
    ('negative-zero-add', 'add', 0x80000000, 0x80000000, 0),
    ('normal-halfway-to-min-normal', 'mul', 0x3f7fffff, 0x00800000, 0),
    ('normal-below-halfway', 'mul', 0x3f7ffffe, 0x00800000, 0),
    ('normal-to-subnormal-positive', 'mul', 0x00800000, 0x3f000000, 0),
    ('normal-to-subnormal-negative', 'mul', 0x80800000, 0x3f000000, 0),
    ('quant-scale-amax-2^-118', 'div', 0x04800000, 0x43e00000, 0),
    ('quant-scale-min-normal', 'div', 0x00800000, 0x43e00000, 0),
    ('subnormal-input-times-one', 'mul', 0x00000001, 0x3f800000, 0),
    ('subnormal-input-amplification', 'mul', 0x00400000, 0x40000000, 0),
    ('subnormal-input-cancellation', 'add', 0x00800000, 0x807fffff, 0),
    ('subnormal-input-normal-sum', 'add', 0x007fffff, 0x00000001, 0),
    ('subnormal-quotient-to-normal', 'div', 0x00000001, 0x00800000, 0),
    ('sqrt-smallest-subnormal', 'sqrt', 0x00000001, 0, 0),
    ('sqrt-smallest-normal', 'sqrt', 0x00800000, 0, 0),
    ('fma-normal-halfway-to-min-normal', 'fma', 0x3f7fffff, 0x00800000, 0),
    ('fma-subnormal-input-to-normal', 'fma', 0x00400000, 0x40000000, 0),
    ('fma-exact-cancellation', 'fma', 0x3f800000, 0x3f800000, 0xbf800000),
    ('fma-fused-rounding-control', 'fma', 0x3f800001, 0x3f7ffffe, 0xbf800000),
]

def expected_case(case):
    _, op, a, b, c = case
    if op == 'sqrt':
        return rne_sqrt(exact(a))
    z = {'mul': lambda: exact(a) * exact(b),
         'div': lambda: exact(a) / exact(b),
         'add': lambda: exact(a) + exact(b),
         'fma': lambda: exact(a) * exact(b) + exact(c)}[op]()
    negative_zero = ((a ^ b) >> 31) != 0 if op in ('mul', 'div') else False
    if op == 'add' and a == b == 0x80000000:
        negative_zero = True
    return rne(z, negative_zero)

QUANT_CASES = [
    ('ordinary', [0x3f000000, 0xbf400000, 0, 0x80000000]),
    ('zeros', [0, 0x80000000, 0, 0x80000000]),
    ('amax-2^-118', [0x04800000, 0x84800000, 0, 0x80000000]),
    ('amax-min-normal', [0x00800000, 0x80800000, 0, 0x80000000]),
    ('all-subnormal', [0x00000001, 0x80000001, 0x007fffff, 0x807fffff]),
]

def quant_expected(words):
    maximum = max(w & 0x7fffffff for w in words)
    raw_scale = rne(exact(maximum) / Fraction(448))
    floor = max(flush(raw_scale), 0x00800000)
    scale = 0x3f800000 if maximum == 0 else floor
    normalized = [rne(exact(w) / exact(scale), bool(w >> 31)) for w in words]
    return {'amax': hx(maximum), 'scale_rne32': hx(raw_scale),
            'scale_floored': hx(floor), 'all_zero': maximum == 0,
            'scale': hx(scale), 'normalized_rne32': list(map(hx, normalized))}
