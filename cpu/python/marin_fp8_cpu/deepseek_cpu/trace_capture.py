"""Fixed-layout, same-step JAXpr replay witnesses, never historical native traces.

The original CPU function is unchanged. Structural augmentation retains its
call/scan/remat/shard-map boundaries. Every original endpoint must match before
this module returns words. Conditional/reduction kernels remain atomic: their
boundary tensors are captured; their implementation scratch is not claimed.
Opaque projection/optimizer callbacks get explicit, separately checked host
replays. All values (including zeros and nonfinite native sentinels) stay private.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax._src import core, flattree as ft
from jax._src.callback import _FlatCallback
from jax._src.sharding_impls import UNSPECIFIED

from . import PROFILE_ID
from . import backend as arithmetic
from . import reference
from . import callback_fp
from .callback_fp import callback_arithmetic

LAYOUT_SCHEMA = "deepseek-intermediate-trace-layout-v1"
CAPTURE_SCHEMA = "deepseek-private-intermediate-trace-v1"
CAPTURE_MODE = "same-step-replay-endpoints-equal-v1"
MAX_WORDS = 392640


class TraceError(ValueError):
    pass


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def _signature(dtype, shape):
    name = str(dtype)
    names = {"float32": ("f32", "raw-u32"), "bfloat16": ("bf16", "bf16-expanded-f32-u32"),
             "int32": ("i32", "raw-u32"), "uint32": ("u32", "raw-u32"),
             "bool": ("bool", "raw-low-bits-u32"), "uint8": ("u8", "raw-low-bits-u32")}
    if name == "key<fry>":
        return "u32", tuple(shape) + (2,), "raw-u32", "prng-key-fry-data"
    if name not in names:
        raise TraceError("unsupported trace dtype: " + name)
    logical, encoding = names[name]
    return logical, tuple(shape), encoding, "ssa-output"


def _pack(value, dtype=None):
    if str(getattr(value, "dtype", "")) == "key<fry>":
        value = jax.random.key_data(value)
    raw = np.asarray(jax.device_get(value))
    if dtype is None:
        dtype = _signature(raw.dtype, raw.shape)[0]
    if dtype == "bf16":
        if str(raw.dtype) == "bfloat16":
            return (raw.view(np.uint16).astype(np.uint32) << np.uint32(16)).reshape(-1)
        words = np.asarray(raw, dtype=np.float32).view(np.uint32)
        if np.any(words & 0xffff):
            raise TraceError("BF16 trace value is not an exact expanded code")
        return words.reshape(-1).copy()
    if dtype in ("f32", "i32", "u32"):
        expected = {"f32": np.float32, "i32": np.int32, "u32": np.uint32}[dtype]
        if raw.dtype != np.dtype(expected):
            raise TraceError("trace tensor dtype changed")
        return raw.view(np.uint32).reshape(-1).copy()
    if dtype in ("bool", "u8"):
        expected = np.bool_ if dtype == "bool" else np.uint8
        if raw.dtype != np.dtype(expected):
            raise TraceError("trace low-bit tensor dtype changed")
        return raw.astype(np.uint32).reshape(-1)
    raise TraceError("unknown trace encoding")


def _equal_arrays(actual, expected):
    if len(actual) != len(expected):
        raise TraceError("endpoint leaf inventory changed")
    bad = []
    for index, (a, b) in enumerate(zip(actual, expected)):
        a, b = np.asarray(jax.device_get(a)), np.asarray(jax.device_get(b))
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            bad.append(index)
    if bad:
        raise TraceError("endpoint raw bits differ at leaf indices " + str(bad))


class _HostValues:
    def __init__(self):
        self.values = []

    def add(self, name, value, dtype=None, primitive="host-arithmetic"):
        value = np.asarray(value)
        if dtype is None:
            dtype = _signature(value.dtype, value.shape)[0]
        self.values.append((name, value.copy(), dtype, primitive))
        return value

    def op(self, name, value):
        value = np.asarray(value, dtype=np.float32)
        self.add(name + ".rne32", value, "f32", "host-rne32")
        return self.add(name, arithmetic.f32(value), "f32", "host-ftz")


@callback_arithmetic
def _host_quantize(t, prefix, value, weights=False):
    x = t.add(prefix + ".source", np.asarray(value, dtype=np.float32), "f32", "host-source")
    t.add(prefix + ".absolute", np.abs(x), "f32", "host-abs")
    q = arithmetic.quantize(x, weights=weights)
    amax, divided, floored, empty = [], [], [], []
    normalized = np.empty_like(x)
    for group in q["groups"]:
        r, k = group["row"], group["column"]
        nr, nk = group["shape"]
        sl = (slice(r, r + nr), slice(k, k + nk))
        maximum = np.max(np.abs(x[sl]))
        amax.append(maximum)
        raw_scale = np.float32(maximum / np.float32(448))
        divided.append(raw_scale)
        floored.append(np.maximum(arithmetic.f32(raw_scale), arithmetic.MIN_NORMAL))
        empty.append(maximum == 0)
        normalized[sl] = np.asarray(x[sl] / q["scales"][sl], dtype=np.float32)
    for name, values in (("amax", amax), ("scale-rne32", divided), ("scale-floored", floored)):
        t.add(prefix + "." + name, np.asarray(values, dtype=np.float32), "f32", "host-quant-scale")
    t.add(prefix + ".all-zero", np.asarray(empty, dtype=np.bool_), "bool", "host-quant-zero")
    t.add(prefix + ".scale", q["scales"], "f32", "host-quant-scale")
    t.add(prefix + ".normalized-rne32", normalized, "f32", "host-div")
    t.add(prefix + ".normalized", arithmetic.f32(normalized), "f32", "host-ftz")
    t.add(prefix + ".codes", q["codes"], "u8", "host-e4m3fn-rne")
    t.add(prefix + ".expanded", arithmetic.decode_e4(q["codes"]), "f32", "host-e4m3fn-decode")
    return q


@callback_arithmetic
def _host_gemm(t, prefix, qa, qb, server, dry):
    ac, bc = qa["codes"], qb["codes"]
    if max(*ac.shape, *bc.shape) > 128 or ac.shape[1] != bc.shape[1]:
        raise TraceError("host trace supports one admitted partial contraction tile")
    t.add(prefix + ".lhs-e4-expanded", arithmetic.decode_e4(ac), "f32", "host-e4m3fn-decode")
    t.add(prefix + ".rhs-e4-expanded", arithmetic.decode_e4(bc), "f32", "host-e4m3fn-decode")
    exact = arithmetic.code_units(ac).astype(object) @ arithmetic.code_units(bc).astype(object).T
    limbs = np.empty((*exact.shape, 2), dtype=np.uint32)
    for index in np.ndindex(exact.shape):
        signed = int(exact[index])
        if abs(signed) >= 1 << 43:
            raise TraceError("exact dot outside signed 43-bit domain")
        unsigned = signed & ((1 << 64) - 1)
        limbs[index + (0,)], limbs[index + (1,)] = unsigned & 0xffffffff, unsigned >> 32
    t.add(prefix + ".exact-dot-i64-low-high", limbs, "u32", "host-exact-integer-dot")
    if dry:
        raw = np.zeros(exact.shape, dtype=np.float32)
    else:
        raw = server.raw_dot(ac, bc.T)
    t.add(prefix + ".raw-dot-rne32", raw, "f32", "host-exact-dot-rne32")
    left = t.op(prefix + ".lhs-scaled", raw * qa["scales"][:, 0, None])
    right = t.op(prefix + ".rhs-scaled", left * qb["scales"][None, :, 0])
    return t.op(prefix + ".accumulator", np.zeros_like(right) + right)


@callback_arithmetic
def _host_forward(values, server, dry):
    x, w = map(lambda x: np.asarray(x, dtype=np.float32), values)
    t = _HostValues()
    t.add("input", x, "f32", "host-source")
    t.add("master-weight", w, "f32", "host-source")
    x = t.add("compute-input-bf16", arithmetic.bf16(x), "bf16", "host-bf16-rne-ftz")
    w = t.add("compute-weight-bf16", arithmetic.bf16(w), "bf16", "host-bf16-rne-ftz")
    qx, qw = _host_quantize(t, "input-quant", x), _host_quantize(t, "weight-quant", w, True)
    raw = _host_gemm(t, "", qx, qw, server, dry)
    y = t.add("output-bf16", arithmetic.bf16(raw), "bf16", "host-bf16-rne-ftz")
    import ml_dtypes
    return (y.astype(ml_dtypes.bfloat16), qx["codes"], qx["scales"], qw["codes"], qw["scales"]), t


@callback_arithmetic
def _host_backward(values, server, dry, x_dtype, w_dtype):
    dy, xc, xs, wc, ws = values
    qx, qw = {"codes": np.asarray(xc, dtype=np.uint8), "scales": np.asarray(xs, dtype=np.float32)}, {
        "codes": np.asarray(wc, dtype=np.uint8), "scales": np.asarray(ws, dtype=np.float32)}
    t = _HostValues()
    d = t.add("incoming-bf16", arithmetic.bf16(dy), "bf16", "host-bf16-rne-ftz")
    saved_x = t.op("saved-input", arithmetic.decode_e4(qx["codes"]) * qx["scales"])
    qd = _host_quantize(t, "incoming-quant", d)
    wt = {"codes": qw["codes"].T, "scales": qw["scales"].T}
    dx = _host_gemm(t, "dx", qd, wt, server, dry)
    dx = t.add("dx.output-bf16", arithmetic.bf16(dx), "bf16", "host-bf16-rne-ftz")
    qdt = _host_quantize(t, "dw.incoming-transpose-quant", d.T)
    qxt = _host_quantize(t, "dw.saved-input-transpose-quant", saved_x.T)
    dw = _host_gemm(t, "dw", qdt, qxt, server, dry)
    return (dx.astype(x_dtype), dw.astype(w_dtype)), t


@callback_arithmetic
def _host_optimizer(values, mask):
    w, g, m, v, count, lr = values
    w, g, m, v = [np.asarray(x, dtype=np.float32).reshape(-1) for x in (w, g, m, v)]
    count = int(np.asarray(count))
    if count not in (0, 1):
        raise TraceError("optimizer trace admits exactly the two declared steps")
    t = _HostValues()
    for name, val in (("masters", w), ("gradients", g), ("moment-m", m), ("moment-v", v)):
        t.add("source." + name, val, "f32", "host-source")
    t.add("decay-mask", np.asarray(mask, dtype=np.bool_), "bool", "host-public-mask")
    partials = np.empty(len(g) + 1, dtype=np.float32)
    partials[0] = 0
    for index, gradient in enumerate(g):
        partials[index + 1] = reference.fma(gradient, gradient, partials[index])
    t.add("norm.fma-prefixes", partials, "f32", "host-fma-ftz")
    norm = t.op("norm.sqrt", np.sqrt(partials[-1]))
    under = bool(norm < 1)
    t.add("clip.under", np.asarray(under), "bool", "host-less")
    safe = t.add("clip.safe-denominator", np.asarray(1 if under else norm, dtype=np.float32), "f32", "host-select")
    quotient = t.op("clip.quotient", g / safe)
    clipped = t.add("clip.result", g if under else quotient, "f32", "host-select")
    beta1, beta2 = np.float32(.9), np.float32(.95)
    c1, c2 = t.op("beta1.complement", np.float32(1) - beta1), t.op("beta2.complement", np.float32(1) - beta2)
    oldm, newm = t.op("m.old-product", beta1 * m), t.op("m.gradient-product", c1 * clipped)
    mnext = t.op("m.sum", oldm + newm)
    oldv = t.op("v.old-product", beta2 * v)
    square = t.op("v.gradient-square", clipped * clipped)
    newv = t.op("v.gradient-product", c2 * square)
    vnext = t.op("v.sum", oldv + newv)
    # Both public iteration positions exist in BOTH steps. The inactive second
    # product is a defined replay value; active flags identify the used prefix.
    powers = np.empty((2, 2), dtype=np.float32)
    p1, p2 = np.float32(1), np.float32(1)
    for index in range(2):
        p1, p2 = arithmetic.f32(p1 * beta1), arithmetic.f32(p2 * beta2)
        powers[index] = p1, p2
    t.add("bias.powers", powers, "f32", "host-public-bounded-products")
    t.add("bias.active", np.asarray([True, count == 1], dtype=np.bool_), "bool", "host-public-counter-mask")
    bias1, bias2 = t.op("bias1", np.float32(1) - powers[count, 0]), t.op("bias2", np.float32(1) - powers[count, 1])
    mh, vh = t.op("m.bias-corrected", mnext / bias1), t.op("v.bias-corrected", vnext / bias2)
    root = t.op("direction.sqrt", np.sqrt(vh))
    denominator = t.op("direction.denominator", root + np.float32(1e-8))
    direction = t.op("direction.ratio", mh / denominator)
    decay_product = t.op("decay.product", w * np.float32(.1))
    decay = t.add("decay.selected", np.where(mask, decay_product, np.float32(0)), "f32", "host-select")
    direction = t.op("direction.decayed", direction + decay)
    rate = np.float32(lr)
    updated = np.asarray([reference.fma(-rate, d, old) for d, old in zip(direction, w)], dtype=np.float32)
    t.add("masters.updated", updated, "f32", "host-fma-ftz")
    updates = t.op("updates", -rate * direction)
    return (updated, mnext, vnext, updates, np.asarray(norm, dtype=np.float32), clipped), t


def _closure(function):
    if not inspect.isfunction(function):
        raise TraceError("unsupported opaque callback identity")
    return dict(zip(function.__code__.co_freevars, [cell.cell_contents for cell in (function.__closure__ or ())]))


def _callback_description(e, path, server):
    callback = e.params["callback"]
    function = callback.callback_func
    name = function.__qualname__
    closure = _closure(function)
    shapes = [np.zeros(v.aval.shape, dtype=v.aval.dtype) for v in e.invars]
    if name.endswith(".host_forward"):
        kind, tag = "forward", closure.get("tag")
        if type(tag) is not int:
            raise TraceError("projection callback lacks a static public tag")
        phase = "forward-remat" if ":remat2/" in path else "forward"
        prefix = f"projection-{tag}.{phase}"
        _, dry = _host_forward(shapes, server, True)
        replay = lambda args: _host_forward(args, server, False)
    elif name.endswith(".host_backward"):
        kind, tag, phase = "backward", closure.get("tag"), "backward"
        if type(tag) is not int:
            raise TraceError("backward callback lacks a static public tag")
        prefix = f"projection-{tag}.backward"
        # A zero quantized group has the declared scale1, not a zero scale.
        shapes[2].fill(1); shapes[4].fill(1)
        xd, wd = closure["x_dtype"], closure["w_dtype"]
        _, dry = _host_backward(shapes, server, True, xd, wd)
        replay = lambda args: _host_backward(args, server, False, xd, wd)
    elif name.endswith("build_step.<locals>.step.<locals>.<lambda>"):
        kind, phase, prefix = "optimizer", "optimizer", "optimizer"
        mask = np.asarray(closure["mask"], dtype=np.bool_)
        _, dry = _host_optimizer(shapes, mask)
        replay = lambda args: _host_optimizer(args, mask)
    else:
        raise TraceError("unapproved opaque callback: " + name)
    specs = []
    for field_name, value, dtype, primitive in dry.values:
        field_name = field_name.lstrip(".")
        specs.append({"field": field_name, "shape": tuple(value.shape), "dtype": dtype,
                      "primitive": primitive, "phase": phase, "role": prefix + "." + field_name})
    count = sum(math.prod(spec["shape"]) for spec in specs)

    def wrapped(*args):
        original_outputs = callback(*args)
        replay_outputs, captured = replay(args)
        _equal_arrays(replay_outputs, original_outputs)
        if len(captured.values) != len(specs):
            raise TraceError("callback trace inventory changed")
        packed = []
        for spec, (field_name, value, dtype, primitive) in zip(specs, captured.values):
            if (field_name.lstrip(".") != spec["field"] or tuple(value.shape) != spec["shape"]
                    or dtype != spec["dtype"] or primitive != spec["primitive"]):
                raise TraceError("callback trace layout changed with values")
            packed.append(_pack(value, dtype))
        return [*original_outputs, np.concatenate(packed).astype(np.uint32)]

    return wrapped, specs, count


@dataclass
class _Record:
    semantic_id: str
    variable: Any
    index: tuple
    dtype: str
    shape: tuple
    encoding: str
    primitive: str
    scope: str
    phase: str
    role: str
    packed_slice: tuple | None = None


def _native_record(semantic_id, variable, primitive, scope, phase):
    dtype, shape, encoding, role = _signature(variable.aval.dtype, variable.aval.shape)
    return _Record(semantic_id, variable, (), dtype, shape, encoding, primitive,
                   scope or "step", phase, role)


def _augment(jaxpr, server, path="root", inherited_scope="step", inherited_phase="step"):
    records, equations = [], []
    for index, variable in enumerate(jaxpr.all_invars):
        records.append(_native_record(path + f"/input{index:04d}", variable, "input",
                                      inherited_scope, inherited_phase))
    for position, equation in enumerate(jaxpr.eqns):
        name = equation.primitive.name
        key = path + f"/e{position:04d}:{name}"
        scope = str(equation.source_info.name_stack) or inherited_scope or "step"
        phase = "backward" if "transpose(" in scope else inherited_phase
        parameters = dict(equation.params)
        outputs = [core.Var(v.aval) if isinstance(v, core.DropVar) else v for v in equation.outvars]
        child_records = []
        if name in ("jit", "remat2", "scan", "shard_map"):
            child_phase = "backward" if name == "scan" and parameters["reverse"] else phase
            child, child_records = _augment(parameters["jaxpr"], server, key + "/body", scope, child_phase)
            parameters["jaxpr"] = child
            if name == "jit":
                parameters["out_shardings"] = (*parameters["out_shardings"], *(UNSPECIFIED for _ in child_records))
                parameters["out_layouts"] = (*parameters["out_layouts"], *(None for _ in child_records))
            elif name == "shard_map":
                parameters["out_specs"] = (*parameters["out_specs"], *(jax.sharding.PartitionSpec() for _ in child_records))
            elif name == "scan":
                carry, ys = parameters["ft_out"].unpack()
                parameters["ft_out"] = ft.pack((ft.nones(len(carry)), ft.nones(len(ys) + len(child_records))))
            if name == "shard_map":
                avals = [*[v.aval for v in equation.outvars], *[
                    core.unshard_aval(parameters["mesh"], parameters["check_vma"],
                                      jax.sharding.PartitionSpec(), record.variable.aval)
                    for record in child_records]]
            else:
                with equation.ctx.manager:
                    avals, _ = equation.primitive.abstract_eval(*[v.aval for v in equation.invars], **parameters)
            outputs.extend(core.Var(aval) for aval in list(avals)[len(outputs):])
            for variable, record in zip(outputs[len(equation.outvars):], child_records):
                if name == "scan":
                    for iteration in range(parameters["length"]):
                        records.append(_Record(**dict(record.__dict__,
                            semantic_id=record.semantic_id.replace(key + "/body/", key + f"/iter{iteration:04d}/", 1),
                            variable=variable, index=(iteration, *record.index))))
                else:
                    records.append(_Record(**dict(record.__dict__, variable=variable)))
        elif name == "pure_callback":
            if server is None:
                raise TraceError("opaque callbacks require the explicitly supplied Ozaki server")
            wrapped, specs, count = _callback_description(equation, key, server)
            parameters["callback"] = _FlatCallback(wrapped, jax.tree_util.tree_structure((tuple([0] * len(equation.invars)), {})))
            # wrapped accepts the original flat arguments and returns a flat
            # list, matching the callback's original flat result convention.
            parameters["result_avals"] = (*parameters["result_avals"], core.ShapedArray((count,), np.dtype(np.uint32)))
            packed = core.Var(core.ShapedArray((count,), np.dtype(np.uint32)))
            outputs.append(packed)
            start = 0
            for spec in specs:
                size = math.prod(spec["shape"])
                encoding = {"f32": "raw-u32", "bf16": "bf16-expanded-f32-u32", "i32": "raw-u32",
                            "u32": "raw-u32", "bool": "raw-low-bits-u32", "u8": "raw-low-bits-u32"}[spec["dtype"]]
                records.append(_Record(key + "/host/" + spec["field"], packed, (), spec["dtype"],
                    spec["shape"], encoding, spec["primitive"], "host/" + spec["role"],
                    spec["phase"], spec["role"], (start, start + size)))
                start += size
        equations.append(equation.replace(outvars=outputs, params=parameters))
        for index, variable in enumerate(outputs[:len(equation.outvars)]):
            records.append(_native_record(key + f"/out{index}", variable, name, scope, phase))
    return jaxpr.replace(eqns=equations, outvars=[*jaxpr.outvars, *[record.variable for record in records]]), records


@dataclass(frozen=True)
class TraceCapture:
    layout: dict
    words: tuple
    provenance: dict

    @property
    def words_hex(self):
        return tuple(f"{word:08x}" for word in self.words)

    def to_payload(self):
        return {"schema": CAPTURE_SCHEMA, "layout": self.layout, "words": list(self.words),
                "provenance": self.provenance}


class TracePlan:
    @classmethod
    def build(cls, step_function, *example_args, server=None):
        if jax.default_backend() != "cpu" or jax.config.jax_enable_x64 or len(jax.devices()) != 1:
            raise TraceError("trace replay requires the approved single-device CPU/x64-disabled profile")
        closed, output_shape, static_output = eqx.filter_make_jaxpr(step_function)(*example_args)
        augmented, records = _augment(closed, server)
        dynamic, static = eqx.partition((example_args, {}), eqx.is_array)
        flat, tree = jax.tree_util.tree_flatten(dynamic)
        entries, offset = [], 0
        for record in records:
            count = math.prod(record.shape)
            entries.append({"semantic_id": record.semantic_id, "primitive": record.primitive,
                "scope": record.scope or "step", "phase": record.phase or "step", "role": record.role,
                "dtype": record.dtype, "shape": list(record.shape), "offset": offset,
                "count": count, "encoding": record.encoding})
            offset += count
        if offset == 0 or offset > MAX_WORDS:
            raise TraceError("trace word census exceeds approved admission: " + str(offset))
        if len({entry["semantic_id"] for entry in entries}) != len(entries):
            raise TraceError("duplicate structural trace semantic ID")
        source_hashes = {Path(module.__file__).name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                         for module in (arithmetic, reference, callback_fp)}
        source_hashes["trace_capture.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        seed = {"schema": "deepseek-trace-plan-v1", "profile_id": PROFILE_ID,
                "entries": entries, "source_sha256": source_hashes,
                "coverage": "structural-SSA-call-scan-remat-shard-map;conditional-and-reducer-kernel-boundaries;explicit-host-replay"}
        plan_sha = hashlib.sha256(_canonical(seed)).hexdigest()
        self = cls()
        self._layout_json = _canonical({"schema": LAYOUT_SCHEMA, "profile_id": PROFILE_ID,
                                       "plan_sha256": plan_sha, "entries": entries})
        self.word_count, self._records, self._tree, self._static = offset, records, tree, static
        self._input_signatures = [(tuple(value.shape), str(value.dtype)) for value in flat]
        self._output_count = len(closed.outvars)
        self._source_sha256 = source_hashes
        self._server = server
        self._augmented = augmented
        self._compiled = jax.jit(lambda *args: core.eval_jaxpr(augmented, augmented.consts, *args))
        return self

    @property
    def layout(self):
        return json.loads(self._layout_json)

    def capture(self, args_tuple, baseline_result):
        dynamic, static = eqx.partition((tuple(args_tuple), {}), eqx.is_array)
        flat, tree = jax.tree_util.tree_flatten(dynamic)
        if tree != self._tree or [(tuple(value.shape), str(value.dtype)) for value in flat] != self._input_signatures:
            raise TraceError("step input tree/dtype/shape differs from approved trace plan")
        if eqx.tree_equal(static, self._static) is not True:
            raise TraceError("step static arguments differ from approved trace plan")
        before = self._server.calls if self._server is not None else 0
        outputs = jax.block_until_ready(self._compiled(*flat))
        expected = jax.tree_util.tree_leaves(eqx.filter(baseline_result, eqx.is_array))
        _equal_arrays(outputs[:self._output_count], expected)
        tensors = outputs[self._output_count:]
        words = []
        role_values = {}
        for record, value in zip(self._records, tensors):
            for index in record.index:
                value = value[index]
            if record.packed_slice is not None:
                start, end = record.packed_slice
                packed = np.asarray(jax.device_get(value), dtype=np.uint32)[start:end].reshape(-1)
            else:
                packed = _pack(value, record.dtype)
            if packed.size != math.prod(record.shape):
                raise TraceError("trace tensor shape changed")
            words.extend(map(int, packed))
            if record.role.startswith("projection-"):
                if record.role in role_values:
                    raise TraceError("duplicate semantic host callback role")
                role_values[record.role] = packed
        for role, values in role_values.items():
            if ".forward." in role:
                remat = role.replace(".forward.", ".forward-remat.")
                if remat in role_values and not np.array_equal(values, role_values[remat]):
                    raise TraceError("forward/rematerialized host values disagree: " + role)
        if len(words) != self.word_count:
            raise TraceError("trace vector differs from approved word census")
        provenance = {"capture_mode": CAPTURE_MODE, "baseline_endpoint_bit_equal": True,
            "endpoint_leaf_count": self._output_count, "original_native_internal_trace": False,
            "complete_preoptimization_scratch": False,
            "atomic_kernels": ["cond", "scatter", "scatter-add", "reductions"],
            "host_callback_replays_checked": True,
            "exact_integer_encoding": "signed-i64 two's-complement low-u32 then high-u32, final shape axis2",
            "inactive_bias_power_slot": "both public positions computed; active flag selects actual completed-step prefix",
            "auxiliary_ozaki_calls": (self._server.calls - before) if self._server is not None else 0,
            "source_sha256": dict(self._source_sha256), "cryptographic_proof_generated": False}
        return TraceCapture(self.layout, tuple(words), provenance)
