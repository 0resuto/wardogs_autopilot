"""Logs sidebar section tests: switches, inventory, snapshots and recording."""

import os
import tempfile
import time
import unittest
from typing import Any
from unittest.mock import patch

from PySide6.QtWidgets import QApplication

from autopilot.common.config import AppConfig
from autopilot.ui.tabs import logs_tab as logs_tab_mod
from autopilot.ui.tabs.logs_tab import LogsTab
from tests.code_quality_harness import QT_APP  # noqa: F401


class _FakeLogLocator:
    def __init__(self) -> None:
        self.collect: list[bool] = []

    def set_collect_fail_logs(self, enabled: bool) -> None:
        self.collect.append(enabled)

    def snapshot_debug(self):
        return None, None, None, None


class _FakeRecorder:
    """Stand-in for ManualDriveRecorder (no thread, no file)."""

    instances: list["_FakeRecorder"] = []

    def __init__(self, **_kwargs: Any) -> None:
        self.starts = 0
        self.stops = 0
        _FakeRecorder.instances.append(self)

    def start(self) -> None:
        self.starts += 1

    def stop(self) -> None:
        self.stops += 1


class TestLogsSection(unittest.TestCase):
    def setUp(self):
        _FakeRecorder.instances.clear()
        self.cfg = AppConfig()
        self.saved = 0
        self.loc = _FakeLogLocator()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tab = self._tab()

    def _tab(self) -> LogsTab:
        tab = LogsTab(
            None,
            self.cfg,
            save_cfg_fn=lambda: setattr(self, "saved", self.saved + 1),
            loc_thread_supplier=lambda: self.loc,
            app_cfg=self.cfg,
        )
        tab.output_dir = self.tmp.name
        tab.refresh_files()
        return tab

    def test_nav_log_switch_is_persisted(self):
        self.tab.nav_ck.setChecked(True)

        self.assertTrue(self.tab.nav_log_enabled())
        self.assertTrue(self.cfg.navigator.debug)
        self.assertTrue(self.tab.cfg["navigator"]["debug"])
        self.assertEqual(self.saved, 1)

        self.tab.nav_ck.setChecked(False)
        self.assertFalse(self.cfg.navigator.debug)
        self.assertEqual(self.saved, 2)

    def test_collect_fail_logs_reaches_the_locator(self):
        self.tab.collect_ck.setChecked(True)

        self.assertEqual(self.loc.collect, [True])
        self.assertTrue(self.cfg.debug.collect_fail_logs)
        self.assertTrue(self.tab.cfg["debug"]["collect_fail_logs"])
        self.assertEqual(self.saved, 1)

    def test_inventory_lists_files_and_counts_the_runs(self):
        for name in (
            "autopilot.log",
            "crash.log",
            "nav_dbg_20260101_101010.jsonl",
            "nav_dbg_20260101_111111.jsonl",
            "manual_dbg_20260101_121212.jsonl",
            "debug_fail_20260101_131313_001.json",
            "debug_fail_20260101_131313_002.txt",
        ):
            with open(os.path.join(self.tmp.name, name), "wb") as fh:
                fh.write(b"0123456789")
        os.makedirs(os.path.join(self.tmp.name, "snapshot_20260101_141414_000"))

        self.tab.refresh_files()

        rows = [lbl.text() for lbl in self.tab._file_rows]
        self.assertEqual(rows[:2], ["10 B", "10 B"])
        self.assertEqual(rows[2:], ["2", "1", "2", "1"])
        self.assertIn("nav_dbg_20260101_111111.jsonl", self.tab._file_rows[2].toolTip())
        for btn in self.tab._file_buttons:
            self.assertTrue(btn.isEnabled())
            self.assertTrue(str(btn.property("path")).endswith(".log"))

    def test_inventory_marks_missing_files(self):
        self.tab.refresh_files()

        self.assertEqual(self.tab._file_rows[0].text(), "missing")
        self.assertFalse(self.tab._file_buttons[0].isEnabled())
        self.assertEqual([lbl.text() for lbl in self.tab._file_rows[2:]], ["0", "0", "0", "0"])

    def test_last_reject_is_shown_and_copied(self):
        self.tab.set_last_reject("no_match_global: index miss")

        self.assertEqual(self.tab.dbg_text.text(), "no_match_global: index miss")
        self.tab.copy_debug()
        self.assertEqual(QApplication.clipboard().text(), "no_match_global: index miss")

    def test_snapshot_without_a_locator_reports_the_reason(self):
        self.tab.get_loc = lambda: None

        self.tab.save_debug_frame()

        self.assertIn("Locator not active", self.tab.save_status_lbl.text())
        self.assertTrue(self.tab.save_snap_btn.isEnabled())

    def test_snapshot_without_a_frame_reports_the_failure(self):
        self.tab.save_debug_frame()

        self.assertTrue(
            self._pump(lambda: "Save failed" in self.tab.save_status_lbl.text()),
            self.tab.save_status_lbl.text(),
        )
        self.assertTrue(self.tab.save_snap_btn.isEnabled())
        self.assertEqual(self.tab.save_snap_btn.text(), "Save frame")

    def _pump(self, predicate: Any, timeout: float = 3.0) -> bool:
        """Spin the Qt loop until a worker-thread signal lands (or timeout)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            QApplication.processEvents()
            if predicate():
                return True
            time.sleep(0.02)
        return bool(predicate())

    def test_manual_recording_starts_and_stops_from_the_logs_section(self):
        with patch.object(logs_tab_mod, "ManualDriveRecorder", _FakeRecorder):
            self.tab.manual_ck.setChecked(True)
            self.tab.refresh_files()
            self.assertEqual(len(_FakeRecorder.instances), 1)
            self.assertEqual(_FakeRecorder.instances[0].starts, 1)
            self.assertIn("recording your driving", self.tab.files_status.text())

            self.tab.stop_manual_record()

        self.assertEqual(_FakeRecorder.instances[0].stops, 1)
        self.assertFalse(self.tab.manual_ck.isChecked())
        self.assertNotIn("recording your driving", self.tab.files_status.text())

    def test_manual_recording_is_refused_without_a_locator(self):
        self.tab.get_loc = lambda: None

        self.tab.manual_ck.setChecked(True)

        self.assertFalse(self.tab.manual_ck.isChecked())
