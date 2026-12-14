"""Small public tests of the standard Darwin ARM64 fenv guard, no model inputs."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
import importlib.util
from pathlib import Path
import threading
import unittest
from unittest import mock

from . import callback_fp as fp
import platform


def state(fpcr=0, fpsr=0):
    return bytes(fp._Fenv(fpsr=fpsr, fpcr=fpcr))


@contextmanager
def controlled_environment(snapshot):
    api = fp._api()
    saved = api.capture()
    api.install(snapshot)
    try:
        yield
    finally:
        api.restore(saved)


@unittest.skipUnless(platform.system() == 'Darwin' and platform.machine() == 'arm64',
                     'current callback numerical profile requires Darwin ARM64')
class GuardTests(unittest.TestCase):
    def setUp(self):
        self.api = fp._api()
        self.before = self.api.capture()

    def tearDown(self):
        # Keep the test process clean even if an assertion fails.
        self.api.restore(self.before)
        self.assertEqual(fp._stack(), [])

    def test_system_default_and_readonly_snapshot(self):
        before = self.api.capture()
        metadata = fp.environment_snapshot()
        self.assertEqual(self.api.default, state())
        self.assertEqual(ctypes.sizeof(fp._Fenv), 16)
        self.assertEqual(metadata['target'], 'Darwin-arm64')
        self.assertEqual(self.api.capture(), before)

    def test_success_restores_complete_nondefault_fpcr_and_fpsr(self):
        entry = state(0x01c00000, 0x18)
        with controlled_environment(entry):
            with fp.gradual_rne():
                self.assertEqual(self.api.capture(), state())
                # Arithmetic may raise status bits while preserving the mode.
                self.api.install(state(0, 0x10))
            self.assertEqual(self.api.capture(), entry)

    def test_python_exception_is_propagated_after_exact_restoration(self):
        entry = state(0x01400000, 0x90)
        error = ValueError('public test sentinel')
        with controlled_environment(entry):
            with self.assertRaises(ValueError) as raised:
                with fp.gradual_rne():
                    self.api.install(state(0, 0x18))
                    raise error
            self.assertIs(raised.exception, error)
            self.assertEqual(self.api.capture(), entry)

    def test_base_exception_also_restores(self):
        entry = state(0x01800000, 0x10)
        with controlled_environment(entry):
            with self.assertRaises(KeyboardInterrupt):
                with fp.gradual_rne():
                    raise KeyboardInterrupt()
            self.assertEqual(self.api.capture(), entry)

    def test_nesting_restores_enclosing_status_and_final_parent(self):
        entry = state(0x01c00000, 0x90)
        with controlled_environment(entry):
            with fp.gradual_rne():
                self.api.install(state(0, 0x18))
                enclosing = self.api.capture()
                with fp.gradual_rne():
                    self.assertEqual(self.api.capture(), state())
                    self.api.install(state(0, 0x10))
                self.assertEqual(self.api.capture(), enclosing)
            self.assertEqual(self.api.capture(), entry)

    def test_decorator_preserves_metadata_and_guards_all_argument_arithmetic(self):
        @fp.callback_arithmetic
        def example(value, *, marker=1):
            """Public helper."""
            self.assertEqual(self.api.capture(), state())
            return value + marker

        with controlled_environment(state(0x01000000, 0x18)):
            prior = self.api.capture()
            self.assertEqual(example(3, marker=4), 7)
            self.assertEqual(self.api.capture(), prior)
        self.assertEqual(example.__name__, 'example')
        self.assertEqual(example.__doc__, 'Public helper.')
        self.assertTrue(callable(example.__wrapped__))

    def test_thread_local_isolation_and_exact_restore(self):
        first = threading.Barrier(2)
        second = threading.Barrier(2)
        a_state, b_state = state(0x01c00000, 0x10), state(0x01800000, 0x18)

        def worker_a():
            with controlled_environment(a_state):
                with fp.gradual_rne():
                    first.wait(timeout=5)
                    second.wait(timeout=5)
                    # Barrier timeout bookkeeping can raise INEXACT; status
                    # may change during a valid scope, but its control may not.
                    self.assertEqual(fp._Fenv.from_buffer_copy(self.api.capture()).fpcr, 0)
                return self.api.capture() == a_state

        def worker_b():
            with controlled_environment(b_state):
                first.wait(timeout=5)
                self.assertEqual(self.api.capture(), b_state)
                with fp.gradual_rne():
                    self.assertEqual(self.api.capture(), state())
                self.assertEqual(self.api.capture(), b_state)
                second.wait(timeout=5)
                return self.api.capture() == b_state

        with ThreadPoolExecutor(max_workers=2) as pool:
            a, b = pool.submit(worker_a), pool.submit(worker_b)
            self.assertTrue(a.result(timeout=10))
            self.assertTrue(b.result(timeout=10))

    def test_cross_thread_exit_fails_without_mutating_other_thread(self):
        with controlled_environment(state(0x01000000, 0x18)):
            scope = fp.gradual_rne()
            scope.__enter__()
            try:
                def wrong_thread():
                    before = self.api.capture()
                    with self.assertRaises(fp.CallbackFpError):
                        scope.__exit__(None, None, None)
                    return self.api.capture() == before

                with ThreadPoolExecutor(max_workers=1) as pool:
                    self.assertTrue(pool.submit(wrong_thread).result(timeout=5))
            finally:
                scope.__exit__(None, None, None)
            self.assertEqual(self.api.capture(), state(0x01000000, 0x18))

    def test_lifo_exit_and_active_reentry_fail_closed(self):
        outer, inner = fp.gradual_rne(), fp.gradual_rne()
        outer.__enter__()
        inner.__enter__()
        try:
            with self.assertRaises(fp.CallbackFpError):
                outer.__exit__(None, None, None)
            with self.assertRaises(fp.CallbackFpError):
                inner.__enter__()
        finally:
            inner.__exit__(None, None, None)
            outer.__exit__(None, None, None)

    def test_body_mode_change_is_detected_and_prior_state_restored(self):
        entry = state(0x01400000, 0x18)
        with controlled_environment(entry):
            with self.assertRaises(fp.CallbackFpError):
                with fp.gradual_rne():
                    self.api.install(state(0x01000000, 0))
            self.assertEqual(self.api.capture(), entry)

    def test_entry_verification_failure_restores_prior_state(self):
        entry = state(0x01c00000, 0x90)
        with controlled_environment(entry):
            with mock.patch.object(self.api, 'verify_mode', side_effect=fp.CallbackFpError('public failure')):
                with self.assertRaises(fp.CallbackFpError):
                    with fp.gradual_rne():
                        self.fail('body must not execute')
            self.assertEqual(self.api.capture(), entry)

    def test_install_failure_fails_closed_and_attempts_restoration(self):
        entry = state(0x01800000, 0x18)
        real_install = self.api.install
        calls = []

        def fail_first(snapshot):
            calls.append(snapshot)
            if len(calls) == 1:
                raise fp.CallbackFpError('public installation failure')
            real_install(snapshot)

        with controlled_environment(entry):
            with mock.patch.object(self.api, 'install', side_effect=fail_first):
                with self.assertRaises(fp.CallbackFpError):
                    with fp.gradual_rne():
                        self.fail('body must not execute')
            self.assertEqual(self.api.capture(), entry)
        self.assertEqual(calls, [state(), entry])

    def test_missing_system_api_fails_closed(self):
        with mock.patch.object(fp.ctypes, 'CDLL', side_effect=OSError('public missing symbol')):
            with self.assertRaises(fp.CallbackFpError):
                fp._DarwinArm64()

    def test_unsupported_host_fails_closed(self):
        with mock.patch.object(fp.platform, 'machine', return_value='x86_64'):
            with self.assertRaises(fp.CallbackFpError):
                fp._DarwinArm64()

    def test_deferred_functions_are_rejected(self):
        async def asynchronous():
            return 1

        def generator():
            yield 1

        for function in (asynchronous, generator):
            with self.assertRaises(fp.CallbackFpError):
                fp.callback_arithmetic(function)

    def test_deferred_return_is_rejected_and_state_restored(self):
        @fp.callback_arithmetic
        def returns_generator():
            return iter((1, 2)) if False else (x for x in (1, 2))

        entry = state(0x01000000, 0x10)
        with controlled_environment(entry):
            with self.assertRaises(fp.CallbackFpError):
                returns_generator()
            self.assertEqual(self.api.capture(), entry)


if __name__ == '__main__':
    unittest.main(verbosity=2)
