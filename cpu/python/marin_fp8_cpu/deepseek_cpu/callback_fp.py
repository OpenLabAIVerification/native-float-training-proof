"""Scoped RN/gradual arithmetic for the supported Darwin ARM64 CPU callbacks.

The surrounding JAX call may enable hardware FZ. Callback helpers implement
gradual IEEE binary32 operations followed by their own explicit flush nodes, so
their arithmetic must run with FZ disabled. Use the scope around the expression
that performs arithmetic, not merely around a helper receiving its result.

Only standard Darwin fenv APIs are used. The complete prior thread environment
(FPCR and FPSR) is restored and checked on every supported exit path. This does
not alter native XLA kernels outside the scope or support another CPU/GPU target.
"""
from __future__ import annotations

import ctypes
import functools
import inspect
import platform
import threading


POLICY_ID = 'darwin-arm64-callback-gradual-rne-explicit-ftz-v1'


class CallbackFpError(RuntimeError):
    """The approved callback floating-point environment could not be enforced."""


class _Fenv(ctypes.Structure):
    # Darwin ARM64 fenv.h declares these exact fields, in this order.
    _fields_ = [('fpsr', ctypes.c_ulonglong), ('fpcr', ctypes.c_ulonglong)]


_FE_TONEAREST = 0
_API = None
_API_LOCK = threading.Lock()
_LOCAL = threading.local()


class _DarwinArm64:
    def __init__(self):
        if platform.system() != 'Darwin' or platform.machine() != 'arm64':
            raise CallbackFpError('callback arithmetic requires the approved Darwin ARM64 target')
        if ctypes.sizeof(_Fenv) != 16:
            raise CallbackFpError('callback floating-point ABI rejected')
        try:
            self.library = ctypes.CDLL(None)
            self.get = self.library.fegetenv
            self.get.argtypes = [ctypes.POINTER(_Fenv)]
            self.get.restype = ctypes.c_int
            self.set = self.library.fesetenv
            self.set.argtypes = [ctypes.POINTER(_Fenv)]
            self.set.restype = ctypes.c_int
            self.get_round = self.library.fegetround
            self.get_round.argtypes = []
            self.get_round.restype = ctypes.c_int
            # Copy the system's read-only FE_DFL_ENV object; never write it.
            default = _Fenv.in_dll(self.library, '_FE_DFL_ENV')
            self.default = bytes(default)
        except (AttributeError, OSError, ValueError):
            raise CallbackFpError('callback floating-point system API unavailable') from None
        decoded = _Fenv.from_buffer_copy(self.default)
        # The approved Darwin ARM64 default is RN, gradual, no traps/status.
        # A changed ABI/default must be reviewed, rather than silently accepted.
        if decoded.fpcr != 0 or decoded.fpsr != 0:
            raise CallbackFpError('callback floating-point default rejected')

    def capture(self):
        result = _Fenv()
        if self.get(ctypes.byref(result)) != 0:
            raise CallbackFpError('callback floating-point environment read failed')
        return bytes(result)

    def install(self, state):
        if type(state) is not bytes or len(state) != ctypes.sizeof(_Fenv):
            raise CallbackFpError('callback floating-point snapshot rejected')
        copy = _Fenv.from_buffer_copy(state)
        if self.set(ctypes.byref(copy)) != 0:
            raise CallbackFpError('callback floating-point environment write failed')

    def verify_mode(self):
        observed = _Fenv.from_buffer_copy(self.capture())
        if observed.fpcr != 0 or self.get_round() != _FE_TONEAREST:
            raise CallbackFpError('callback floating-point arithmetic mode changed')

    def restore(self, state):
        self.install(state)
        if self.capture() != state:
            raise CallbackFpError('callback floating-point exact restoration failed')


def _api():
    global _API
    if _API is None:
        with _API_LOCK:
            if _API is None:
                _API = _DarwinArm64()
    return _API


def _stack():
    if not hasattr(_LOCAL, 'stack'):
        _LOCAL.stack = []
    return _LOCAL.stack


class _Scope:
    def __init__(self):
        self.owner = None
        self.saved = None
        self.active = False

    def __enter__(self):
        if self.active:
            raise CallbackFpError('callback floating-point scope already active')
        api = _api()
        saved = api.capture()
        owner = threading.current_thread()
        stack = _stack()
        self.owner, self.saved, self.active = owner, saved, True
        stack.append(self)
        try:
            api.install(api.default)
            api.verify_mode()
            if api.capture() != api.default:
                raise CallbackFpError('callback floating-point default installation failed')
        except BaseException:
            try:
                api.restore(saved)
            finally:
                stack.pop()
                self.owner = self.saved = None
                self.active = False
            raise
        return self

    def __exit__(self, exception_type, exception, traceback):
        if not self.active or self.owner is not threading.current_thread():
            raise CallbackFpError('callback floating-point scope thread rejected')
        stack = _stack()
        if not stack or stack[-1] is not self:
            raise CallbackFpError('callback floating-point scope order rejected')
        api = _api()
        mode_error = None
        try:
            api.verify_mode()
        except BaseException as error:
            mode_error = error
        try:
            api.restore(self.saved)
        finally:
            # A failed restoration aborts the call. No later call can mistake
            # this scope for a successfully active/restored nested scope.
            stack.pop()
            self.active = False
            self.saved = None
            self.owner = None
        if mode_error is not None:
            raise CallbackFpError('callback floating-point arithmetic mode changed') from None
        return False


def gradual_rne():
    """Return a new synchronous, thread-owned RN/gradual arithmetic scope.

    Nested scopes restore the enclosing scope's exact state. The complete entry
    state is restored after successful calls and Python exceptions. A scope may
    not be transferred across threads, exited out of order, or held across an
    asynchronous suspension.
    """
    return _Scope()


def callback_arithmetic(function):
    """Guard a synchronous helper; preserve its name/signature metadata.

    This preserves ``__wrapped__`` and ``__qualname__``, but cannot preserve code
    closure cells. For JAX callbacks whose closures are inspected by the trace
    planner, put ``with gradual_rne():`` inside the existing function instead.
    """
    if (not callable(function) or inspect.iscoroutinefunction(function)
            or inspect.isgeneratorfunction(function) or inspect.isasyncgenfunction(function)):
        raise CallbackFpError('callback arithmetic requires a synchronous eager helper')

    @functools.wraps(function)
    def guarded(*args, **kwargs):
        with gradual_rne():
            result = function(*args, **kwargs)
            if inspect.isawaitable(result) or inspect.isgenerator(result) or inspect.isasyncgen(result):
                # Calling a synchronous wrapper that returns a deferred body is
                # not an approved guarded callback execution.
                raise CallbackFpError('callback arithmetic returned deferred execution')
            return result
    return guarded


def environment_snapshot():
    """Read public FP control/status words without changing the environment."""
    api = _api()
    state = _Fenv.from_buffer_copy(api.capture())
    return {'target': 'Darwin-arm64', 'fpcr': f'{state.fpcr:016x}',
            'fpsr': f'{state.fpsr:016x}', 'fz_bit24': bool(state.fpcr & (1 << 24)),
            'rounding_bits23_22': (state.fpcr >> 22) & 3,
            'fegetround': api.get_round()}
