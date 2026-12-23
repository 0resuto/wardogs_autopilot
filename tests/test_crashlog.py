"""Unit tests for the crash/traceback logger (output/crash.log hooks).

The hooks patch sys/threading excepthooks and faulthandler, so every test
restores the previous hooks and resets the module's file handle.
"""

from __future__ import annotations

import builtins
import io
import os
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, mock_open, patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from autopilot.common import crashlog  # noqa: E402


class _NoExceptHook:
    """Stand-in for an interpreter whose threading module lacks excepthook."""

    __slots__ = ()


class TestCrashlog(unittest.TestCase):
    def setUp(self):
        self._saved_state = (
            crashlog._LOG,
            sys.excepthook,
            threading.excepthook,
        )
        crashlog._LOG = None

    def tearDown(self):
        log_handle, sys_hook, thread_hook = self._saved_state
        try:
            if crashlog._LOG is not None and crashlog._LOG is not log_handle:
                crashlog._LOG.close()
        except OSError:
            pass
        crashlog._LOG = log_handle
        sys.excepthook = sys_hook
        threading.excepthook = thread_hook

    def _attach_fake_log(self) -> MagicMock:
        handle = MagicMock()
        crashlog._LOG = handle
        return handle

    def test_init_creates_log_installs_hooks_and_survives_failures(self):
        # First init creates output/crash.log, installs all hooks, and later
        # calls are idempotent.
        with (
            patch.object(crashlog.os, "makedirs") as makedirs,
            patch.object(builtins, "open", mock_open()) as opener,
            patch.object(crashlog.faulthandler, "enable") as enable,
        ):
            first = crashlog.init()
            second = crashlog.init()

        handle = opener.return_value
        self.assertIs(first, handle)
        self.assertIs(second, handle)
        makedirs.assert_called_once_with("output", exist_ok=True)
        opener.assert_called_once_with(os.path.join("output", "crash.log"), "a", encoding="utf-8")
        header = "".join(call.args[0] for call in handle.write.call_args_list)
        self.assertIn("===== startup ", header)
        self.assertIn(sys.version.split()[0], header)
        handle.flush.assert_called()
        self.assertIs(sys.excepthook, crashlog._excepthook)
        self.assertIs(threading.excepthook, crashlog._thread_hook)
        enable.assert_called_once_with(file=handle, all_threads=True)

        # An interpreter without threading.excepthook (or a failing
        # faulthandler) still ends up with an open log.
        real_thread_hook = threading.excepthook
        crashlog._LOG = None
        with (
            patch.object(crashlog.os, "makedirs"),
            patch.object(builtins, "open", mock_open()),
            patch.object(crashlog, "threading", _NoExceptHook()),
            patch.object(crashlog.faulthandler, "enable", side_effect=RuntimeError("no stderr")),
        ):
            crashlog.init()
            self.assertIsNotNone(crashlog._LOG)
        self.assertIs(threading.excepthook, real_thread_hook)

        # Real file on disk under the current working directory.
        crashlog._LOG = None
        previous_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                with patch.object(crashlog.faulthandler, "enable"):
                    crashlog.init()
                self.assertIsNotNone(crashlog._LOG)
                crashlog.write(ValueError, ValueError("disk full"))
                crashlog.write(None, "probe message")
                log_file = crashlog._LOG
                assert isinstance(log_file, io.TextIOBase)
                log_file.close()
                with open(os.path.join(tmp, "output", "crash.log"), encoding="utf-8") as fh:
                    text = fh.read()
            finally:
                os.chdir(previous_cwd)
        self.assertIn("===== startup ", text)
        self.assertIn("ValueError: disk full", text)
        self.assertIn("probe message", text)

    def test_write_formats_messages_and_renders_tracebacks(self):
        # Before init every write is a no-op.
        crashlog.write(ValueError, ValueError("ignored"))
        crashlog.log("ignored")
        crashlog.log("ignored without exception")
        self.assertIsNone(crashlog._LOG)

        handle = self._attach_fake_log()

        # Exception type + value, empty record, and plain message variants.
        crashlog.write(ValueError, ValueError("bad input"))
        crashlog.write()
        crashlog.log("plain tag")
        crashlog.write(None, "plain message")
        text = "".join(call.args[0] for call in handle.write.call_args_list)
        self.assertTrue(text.startswith("\n--- "))
        self.assertIn("Error: bad input", text)
        self.assertIn("(no message)", text)
        self.assertIn("error: plain tag", text)
        self.assertTrue(text.endswith("error: plain message\n"))
        self.assertEqual(handle.flush.call_count, 4)

        # log(tag, exc) and write(type, exc, tb) print full tracebacks.
        handle.reset_mock()
        try:
            raise KeyError("missing")
        except KeyError as exc:
            crashlog.log("lookup failed", exc)
            crashlog.write(type(exc), exc, exc.__traceback__)

        self.assertGreaterEqual(handle.write.call_count, 2)
        printed = "".join(call.args[0] for call in handle.write.call_args_list)
        self.assertTrue(printed.startswith("\n--- "))
        self.assertEqual(printed.count("Traceback (most recent call last):"), 2)
        self.assertEqual(printed.count("KeyError: 'missing'"), 2)

        # sys.excepthook / threading.excepthook wrappers forward to write().
        handle.reset_mock()
        try:
            raise RuntimeError("boom")
        except RuntimeError as exc:
            crashlog._excepthook(type(exc), exc, exc.__traceback__)
            args = SimpleNamespace(
                exc_type=type(exc), exc_value=exc, exc_traceback=exc.__traceback__
            )
            crashlog._thread_hook(args)

        forwarded = "".join(call.args[0] for call in handle.write.call_args_list)
        self.assertEqual(forwarded.count("RuntimeError: boom"), 2)
        self.assertEqual(forwarded.count("Traceback (most recent call last):"), 2)

        # Logging failures inside write()/log() never propagate to the caller.
        failing = MagicMock()
        failing.write.side_effect = OSError("disk gone")
        crashlog._LOG = failing
        crashlog.write(ValueError, ValueError("must not raise"))
        crashlog.log("tag", ValueError("must not raise"))
        self.assertEqual(failing.write.call_count, 2)


if __name__ == "__main__":
    unittest.main()
