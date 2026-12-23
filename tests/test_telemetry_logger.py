"""Unit tests for the navigation telemetry JSONL logger.

All files are written under temporary directories; the module's default
``output/`` folder is never touched.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from autopilot.navigation.telemetry import NavTelemetryLogger  # noqa: E402


def _read_lines(path: str) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        return [line for line in fh.read().splitlines() if line]


class TestNavTelemetryLogger(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name

    def test_disabled_logger_explicit_paths_and_open_failures(self):
        logger = NavTelemetryLogger()

        self.assertFalse(logger.is_active)
        logger.open([(1.0, 2.0)], {"ratio": 0.8}, out_dir=self.dir)
        logger.tick({"step": 1}, [], {})
        logger.flush()
        logger.close()

        self.assertIsNone(logger._dbg_f)
        self.assertEqual(os.listdir(self.dir), [])
        self.assertEqual(logger._dbg_buf, [])

        # flush() with a buffer but no open handle leaves the rows untouched.
        logger._dbg_buf = [{"a": 2}]
        logger.flush()
        self.assertEqual(logger._dbg_buf, [{"a": 2}])

        # Explicit path: creates parent dirs, writes the header, ignores reopen.
        path = os.path.join(self.dir, "nested", "run.jsonl")
        logger = NavTelemetryLogger(path)
        self.assertTrue(logger.is_active)

        logger.open([(10.0, 20.0)], {"ratio": 0.8, "name": "тест"})

        self.assertIsNotNone(logger._dbg_f)
        self.assertEqual(logger._dbg_name, path)
        logger.open([(99.0, 99.0)], {"other": True})  # second open is ignored
        logger.close()
        self.assertIsNone(logger._dbg_f)
        logger.close()  # idempotent

        lines = _read_lines(path)
        self.assertEqual(len(lines), 1)
        header = json.loads(lines[0])
        self.assertEqual(header["kind"], "nav-log")
        self.assertIsInstance(header["ts"], float)
        self.assertEqual(header["route"], [[10.0, 20.0]])
        self.assertEqual(header["params"], {"ratio": 0.8, "name": "тест"})

        # A relative path without a directory component needs no makedirs.
        previous = os.getcwd()
        os.chdir(self.dir)
        try:
            relative = NavTelemetryLogger("local.jsonl")
            relative.open([], {})
            relative.close()
            self.assertEqual(
                json.loads(_read_lines(os.path.join(self.dir, "local.jsonl"))[0])["kind"],
                "nav-log",
            )
        finally:
            os.chdir(previous)

        # Opening a path that cannot be written logs a warning and stays closed.
        broken = NavTelemetryLogger(self.dir)  # a directory is not a file
        with self.assertLogs("nav_telemetry", level="WARNING") as logs:
            broken.open([], {})
        self.assertIsNone(broken._dbg_f)
        self.assertEqual(broken._dbg_buf, [])
        self.assertTrue(any("Failed to open nav debug log" in line for line in logs.output))

    def test_tick_auto_opens_batches_at_64_rows_and_close_flushes(self):
        path = os.path.join(self.dir, "auto.jsonl")
        logger = NavTelemetryLogger(path)

        # The first tick opens the log lazily; rows buffer until 64 or close.
        logger.tick({"x": 1}, [(1.0, 2.0)], {"ratio": 0.8})
        logger.tick({"x": 2, "unicode": "привет"}, [(1.0, 2.0)], {"ratio": 0.8})
        self.assertIsNotNone(logger._dbg_f)
        self.assertEqual(len(logger._dbg_buf), 2)
        self.assertEqual(len(_read_lines(path)), 1)  # only the header is flushed

        logger.close()
        logger.close()
        lines = _read_lines(path)
        self.assertEqual(len(lines), 3)
        self.assertEqual(json.loads(lines[0])["kind"], "nav-log")
        self.assertEqual(json.loads(lines[1]), {"x": 1})
        self.assertEqual(json.loads(lines[2]), {"x": 2, "unicode": "привет"})

        # 64 buffered ticks trigger an automatic flush mid-session.
        batch_path = os.path.join(self.dir, "batch.jsonl")
        batch = NavTelemetryLogger(batch_path)
        batch.open([(0.0, 0.0)], {"p": 1})
        try:
            for i in range(63):
                batch.tick({"i": i}, [(0.0, 0.0)], {"p": 1})
            self.assertEqual(len(batch._dbg_buf), 63)
            self.assertEqual(len(_read_lines(batch_path)), 1)

            batch.tick({"i": 63}, [(0.0, 0.0)], {"p": 1})

            self.assertEqual(batch._dbg_buf, [])
            batch_lines = _read_lines(batch_path)
            self.assertEqual(len(batch_lines), 65)
            self.assertEqual(json.loads(batch_lines[1]), {"i": 0})
            self.assertEqual(json.loads(batch_lines[-1]), {"i": 63})
        finally:
            batch.close()

        # Unserializable rows are skipped; the rest of the batch is written.
        rows_path = os.path.join(self.dir, "rows.jsonl")
        rows = NavTelemetryLogger(rows_path)
        rows.open([], {})
        rows._dbg_buf = [{"ok": 1}, {"bad": object()}, {"ok": 2}]
        rows.flush()
        rows.close()
        self.assertEqual(
            [json.loads(line) for line in _read_lines(rows_path)[1:]], [{"ok": 1}, {"ok": 2}]
        )

        # flush() and close() swallow file errors from a broken handle.
        fake = MagicMock()
        fake.flush.side_effect = OSError("disk full")
        broken = NavTelemetryLogger(os.path.join(self.dir, "x.jsonl"))
        broken._dbg_f = fake
        broken._dbg_buf = [{"a": 1}]
        broken.flush()  # must not raise
        fake.write.assert_called_once()
        self.assertEqual(broken._dbg_buf, [])
        fake.close.side_effect = OSError("already closed")
        broken.close()  # must not raise
        fake.close.assert_called_once()
        self.assertIsNone(broken._dbg_f)


if __name__ == "__main__":
    unittest.main()
