"""Tests for the Capture tab's map-cache card and cache status reporting.

The real ``RoiTab`` widget is built against a temporary project root and a fake
map store, so no real map assets, downloads or rebuild threads are involved.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
from PySide6.QtWidgets import QApplication, QMessageBox, QVBoxLayout, QWidget

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from autopilot.common.config import AppConfig  # noqa: E402
from autopilot.ui import theme  # noqa: E402
from autopilot.ui.tabs import roi_cache  # noqa: E402
from autopilot.ui.tabs.roi_cache import RoiCacheMixin, map_cache_status  # noqa: E402
from autopilot.ui.tabs.roi_tab import RoiTab  # noqa: E402

_QT_APP = QApplication.instance() or QApplication([])

_PREVIEWS = (512, 1024)
_SIG = "desat-1.000|ms=2.0|src"
_ARTIFACTS = ("mini_feat.npz", "mini_mu.npy", "mini_gray.txt", "mini_preview_1024.npy")


def _fake_message_box(question_result: Any = None) -> Any:
    if question_result is None:
        question_result = QMessageBox.StandardButton.Yes
    return SimpleNamespace(
        StandardButton=QMessageBox.StandardButton,
        question=MagicMock(return_value=question_result),
        information=MagicMock(),
        critical=MagicMock(),
    )


class _FakeThread:
    """Captures the worker thread that a click handler tries to start."""

    created: list[_FakeThread] = []

    def __init__(self, target: Any = None, args: tuple[Any, ...] = (), daemon: bool = False):
        self.target = target
        self.args = args
        self.daemon = daemon
        self.started = False
        _FakeThread.created.append(self)

    def start(self) -> None:
        self.started = True


class TestMapCacheStatus(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.maps_dir = os.path.join(self.tmp.name, "data", "maps")
        os.makedirs(self.maps_dir)
        self.store = SimpleNamespace(
            catalog_artifacts=lambda _name: dict.fromkeys(_ARTIFACTS, {}),
            gray_sig=lambda _name=None: _SIG,
        )
        for patcher in (
            patch.object(roi_cache, "PROJECT_ROOT", self.tmp.name),
            patch.object(roi_cache.locator, "get_store", return_value=self.store),
            patch.object(roi_cache.locator, "PREVIEW_SIZES", _PREVIEWS),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _write(self, name: str, payload: bytes) -> None:
        with open(os.path.join(self.maps_dir, name), "wb") as fh:
            fh.write(payload)

    def _write_feat(self, sig: str | None = _SIG, gw: int = 4, gh: int = 3) -> None:
        fields: dict[str, Any] = {"gw": np.array(gw), "gh": np.array(gh)}
        if sig is not None:
            fields["gray_sig"] = np.array([sig])
        np.savez(os.path.join(self.maps_dir, "mini_feat.npz"), **fields)

    def _write_core_artifacts(self, *, legacy_previews: bool = False) -> None:
        self._write("mini_mu.npy", b"mu")
        self._write("mini_gray.txt", _SIG.encode())
        self._write("mini_preview_1024.npy", b"preview")
        if legacy_previews:
            self._write("mini_preview_512.npy", b"preview")
        self._write_feat()

    def test_status_reports_not_downloaded_incomplete_ready_stale_and_corrupt(self):
        # Empty selection is neutral, missing map points at the download tool.
        self.assertEqual(map_cache_status(""), ("No map selected", f"{theme.TEXT_DIM}"))
        txt, color = map_cache_status("mini")
        self.assertEqual(color, f"{theme.RED}")
        self.assertEqual(txt, "Not downloaded: run python tools/download_map.py mini")

        # A catalog without artifact entries falls back to the preview names.
        self.store.catalog_artifacts = lambda _name: {}
        txt, color = map_cache_status("mini")
        self.assertEqual(color, f"{theme.RED}")
        self.assertEqual(txt, "Not downloaded: run python tools/download_map.py mini")

        # Only gray.txt present: feat.npz and mu.npy are reported as missing.
        self._write("mini_gray.txt", b"sig")
        txt, color = map_cache_status("mini")
        self.assertEqual(color, f"{theme.RED}")
        self.assertEqual(
            txt, "Cache incomplete: missing feat.npz, mu.npy (re-download the map assets)"
        )
        # With the source PNG present the hint becomes "press Rebuild".
        self._write("mini_map.png", b"png")
        txt, _color = map_cache_status("mini")
        self.assertIn("(press Rebuild)", txt)

        # Legacy catalog: core files exist, preview 512 is missing -> yellow.
        os.remove(os.path.join(self.maps_dir, "mini_gray.txt"))
        self._write_core_artifacts()
        txt, color = map_cache_status("mini")
        self.assertEqual(color, f"{theme.YELLOW}")
        self.assertEqual(txt, "Cache incomplete: missing mini_preview_512.npy (press Rebuild)")
        self.assertIn("(press Rebuild)", map_cache_status("mini")[0])

        # Complete catalog-listed cache: green with tile and palette summary.
        self.store.catalog_artifacts = lambda _name: dict.fromkeys(_ARTIFACTS, {})
        self._write_core_artifacts()
        txt, color = map_cache_status("mini")
        self.assertEqual(color, f"{theme.GREEN}")
        self.assertEqual(txt, "Ready: mu OK, SIFT index OK (12 tiles, desat-1.000), mipmaps OK")

        # Legacy catalog (no artifact list) uses the fallback preview check.
        self.store.catalog_artifacts = lambda _name: {}
        os.remove(os.path.join(self.maps_dir, "mini_preview_1024.npy"))
        self._write_core_artifacts(legacy_previews=True)
        txt, color = map_cache_status("mini")
        self.assertEqual(color, f"{theme.GREEN}")
        self.assertIn("(12 tiles, desat-1.000)", txt)

        # A different gray signature marks the cache as stale (yellow); the
        # hint depends on whether the source PNG is available for a rebuild.
        self._write_feat(sig="luma-1.000|ms=2.0|src")
        os.remove(os.path.join(self.maps_dir, "mini_map.png"))
        txt, color = map_cache_status("mini")
        self.assertEqual(color, f"{theme.YELLOW}")
        self.assertEqual(
            txt, "Cache stale: palette or map version changed — re-download the map assets"
        )
        self._write("mini_map.png", b"png")
        self.assertIn("press Rebuild", map_cache_status("mini")[0])

        # A corrupt feature index falls back to the generic green text.
        self._write("mini_feat.npz", b"not an npz")
        txt, color = map_cache_status("mini")
        self.assertEqual(color, f"{theme.GREEN}")
        self.assertEqual(txt, "Ready: mu OK, SIFT index OK, mipmaps OK")


class _CacheHost(RoiCacheMixin, QWidget):
    """Minimal widget host for the cache-card mixin methods."""

    def __init__(self) -> None:
        QWidget.__init__(self)
        self.cfg: dict[str, Any] = {"map": {"name": "mini"}}
        self.rebuilt: list[str] = []
        self.on_map_rebuilt: Any = self.rebuilt.append
        self.progress: list[str] = []
        self.done: list[str] = []
        self.failed: list[str] = []
        self.download_done: list[str] = []
        self.download_failed: list[str] = []
        self._cache_rebuild_busy = False
        self._cache_download_busy = False
        self.sig_cache_progress = SimpleNamespace(emit=self.progress.append)
        self.sig_cache_done = SimpleNamespace(emit=self.done.append)
        self.sig_cache_failed = SimpleNamespace(emit=self.failed.append)
        self.sig_download_done = SimpleNamespace(emit=self.download_done.append)
        self.sig_download_failed = SimpleNamespace(emit=self.download_failed.append)


class TestRoiCacheMixin(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.maps_dir = os.path.join(self.tmp.name, "data", "maps")
        os.makedirs(self.maps_dir)
        self.store = SimpleNamespace(
            data_maps_dir=self.maps_dir,
            catalog_artifacts=lambda _name: dict.fromkeys(_ARTIFACTS, {}),
            gray_sig=lambda _name=None: _SIG,
            available_maps=lambda: ["mini"],
        )
        for patcher in (
            patch.object(roi_cache, "PROJECT_ROOT", self.tmp.name),
            patch.object(roi_cache.locator, "get_store", return_value=self.store),
            patch.object(roi_cache.locator, "PREVIEW_SIZES", _PREVIEWS),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.box = _fake_message_box()
        box_patcher = patch.object(roi_cache, "QMessageBox", self.box)
        box_patcher.start()
        self.addCleanup(box_patcher.stop)

    def _host(self) -> _CacheHost:
        host = _CacheHost()
        layout = QVBoxLayout(host)
        host._build_cache_card(layout)
        return host

    def _write_file(self, name: str, payload: bytes) -> None:
        with open(os.path.join(self.maps_dir, name), "wb") as fh:
            fh.write(payload)

    def test_card_refresh_states_and_rebuild_flow(self):
        host = self._host()

        # Missing cache: download enabled, rebuild disabled until a source PNG exists.
        self.assertEqual(host._cache_map_sel.currentText(), "mini")
        self.assertIn("Not downloaded", host._cache_status_lbl.text())
        self.assertTrue(host._cache_download_btn.isEnabled())
        self.assertFalse(host._cache_rebuild_btn.isEnabled())
        # With no PNG, clicking Rebuild explains that the source is required.
        host._cache_rebuild_click()
        self.box.critical.assert_called_once()
        self.assertIn("Map Missing", self.box.critical.call_args.args[1])
        self.box.question.assert_not_called()

        self._write_file("mini_map.png", b"png")
        host.cache_status_refresh()
        self.assertTrue(host._cache_rebuild_btn.isEnabled())

        # Busy flags disable both actions regardless of the cache state.
        host._cache_download_busy = True
        host.cache_status_refresh()
        self.assertFalse(host._cache_download_btn.isEnabled())
        self.assertFalse(host._cache_rebuild_btn.isEnabled())
        host._cache_download_busy = False
        host._cache_rebuild_busy = True
        host.cache_status_refresh()
        self.assertFalse(host._cache_rebuild_btn.isEnabled())
        host._cache_rebuild_busy = False

        # An empty selection disables the download button.
        host._cache_map_sel.clear()
        host.cache_status_refresh()
        self.assertEqual(host._cache_status_lbl.text(), "No map selected")
        self.assertFalse(host._cache_download_btn.isEnabled())
        host._cache_map_sel.addItem("mini")

        # Declining the confirmation does not start a rebuild.
        self.box.question.return_value = QMessageBox.StandardButton.No
        host._cache_rebuild_click()
        self.box.question.assert_called_once()
        self.assertFalse(host._cache_rebuild_busy)

        # Confirming starts a daemon worker thread and marks the card busy.
        _FakeThread.created.clear()
        self.box.question.return_value = QMessageBox.StandardButton.Yes
        with patch.object(roi_cache.threading, "Thread", _FakeThread):
            host._cache_rebuild_click()
        self.assertTrue(host._cache_rebuild_busy)
        self.assertFalse(host._cache_rebuild_btn.isEnabled())
        self.assertEqual(host._cache_status_lbl.text(), "Starting rebuild...")
        self.assertEqual(len(_FakeThread.created), 1)
        thread = _FakeThread.created[0]
        self.assertTrue(thread.started)
        self.assertTrue(thread.daemon)
        self.assertEqual(thread.target, host._cache_rebuild_worker)
        self.assertEqual(thread.args, ("mini",))
        host._cache_rebuild_click()  # ignored while busy
        self.assertEqual(len(_FakeThread.created), 1)

        # Worker success emits progress and the done signal; its slot notifies.
        def fake_rebuild(name: str, progress_cb=None) -> None:
            assert progress_cb is not None
            progress_cb(f"rebuilding {name}")

        with patch.object(roi_cache.locator, "rebuild_map_cache", side_effect=fake_rebuild):
            host._cache_rebuild_worker("mini")
        self.assertEqual(host.progress, ["rebuilding mini"])
        self.assertEqual(host.done, ["mini"])
        self.assertEqual(host.failed, [])
        host._cache_rebuild_busy = True
        host._on_cache_done("mini")
        self.assertFalse(host._cache_rebuild_busy)
        self.assertEqual(host.rebuilt, ["mini"])
        self.box.information.assert_called_once()

        # Worker failure logs to crash.log and emits the failed signal.
        with (
            patch.object(roi_cache.locator, "rebuild_map_cache", side_effect=RuntimeError("boom")),
            patch.object(roi_cache.crashlog, "log") as crash_log,
        ):
            host._cache_rebuild_worker("mini")
        crash_log.assert_called_once()
        self.assertEqual(host.failed, ["boom"])
        self.box.critical.reset_mock()
        host._cache_rebuild_busy = True
        host._on_cache_failed("boom")
        self.assertFalse(host._cache_rebuild_busy)
        self.box.critical.assert_called_once()
        self.assertIn("Rebuild failed: boom", self.box.critical.call_args.args[2])
        self.assertEqual(host._cache_status_lbl.text(), "Rebuild error: boom")
        host._on_cache_progress("50%")
        self.assertEqual(host._cache_status_lbl.text(), "50%")

        # A ready cache disables download and explains why in the tooltip.
        for name in _ARTIFACTS:
            self._write_file(name, b"x")
        host.cache_status_refresh()
        self.assertIn("Ready", host._cache_status_lbl.text())
        self.assertFalse(host._cache_download_btn.isEnabled())
        self.assertEqual(host._cache_download_btn.toolTip(), "All map assets are already present")

    def test_download_prompt_guards_and_worker_signals(self):
        host = self._host()
        catalog = {"maps": {"mini": {"archive": {"name": "mini.zip", "size": 2 * 1024 * 1024}}}}
        with open(os.path.join(self.maps_dir, "catalog.json"), "w", encoding="utf-8") as fh:
            json.dump(catalog, fh)

        # Declining the prompt leaves the card idle.
        self.box.question.return_value = QMessageBox.StandardButton.No
        host._cache_download_click()
        prompt = self.box.question.call_args.args[2]
        self.assertIn('Download map assets for "mini"?', prompt)
        self.assertIn("Archive size: 2.0 MB", prompt)
        self.assertFalse(host._cache_download_busy)

        # Confirming starts the download worker thread.
        _FakeThread.created.clear()
        self.box.question.return_value = QMessageBox.StandardButton.Yes
        with patch.object(roi_cache.threading, "Thread", _FakeThread):
            host._cache_download_click()
        self.assertTrue(host._cache_download_busy)
        self.assertFalse(host._cache_download_btn.isEnabled())
        self.assertEqual(host._cache_status_lbl.text(), "Starting download...")
        self.assertEqual(len(_FakeThread.created), 1)
        thread = _FakeThread.created[0]
        self.assertTrue(thread.started)
        self.assertEqual(thread.target, host._cache_download_worker)
        self.assertEqual(thread.args, ("mini", catalog))

        # Guards: busy download or rebuild blocks another click.
        host._cache_download_click()
        host._cache_download_busy = False
        host._cache_rebuild_busy = True
        host._cache_download_click()
        self.assertEqual(len(_FakeThread.created), 1)
        self.assertEqual(self.box.question.call_count, 2)
        host._cache_rebuild_busy = False

        # Worker success reports progress and emits the done signal.
        def success(name, catalog_arg, repo, tag, data_dir, progress=None, **kwargs):
            self.assertEqual(repo, "owner/repo")
            self.assertEqual(tag, "maps_v1")
            self.assertEqual(data_dir, self.maps_dir)
            assert progress is not None
            progress("Downloading 1.0 KB")
            return True

        with (
            patch.object(
                roi_cache.asset_sync, "resolve_repo_tag", return_value=("owner/repo", "maps_v1")
            ),
            patch.object(roi_cache.asset_sync, "download_map", side_effect=success) as download,
        ):
            host._cache_download_worker("mini", {})
        download.assert_called_once()
        self.assertEqual(host.progress, ["Downloading 1.0 KB"])
        self.assertEqual(host.download_done, ["mini"])
        host._cache_download_busy = True
        host._on_download_done("mini")
        self.assertFalse(host._cache_download_busy)
        self.assertEqual(host.rebuilt, ["mini"])
        self.box.information.assert_called_once()

        # Worker failure (download_map returns False) logs and emits failure.
        with (
            patch.object(
                roi_cache.asset_sync, "resolve_repo_tag", return_value=("owner/repo", "maps_v1")
            ),
            patch.object(roi_cache.asset_sync, "download_map", return_value=False),
            patch.object(roi_cache.crashlog, "log") as crash_log,
        ):
            host._cache_download_worker("mini", {})
        crash_log.assert_called_once()
        self.assertEqual(host.download_failed, ["download failed (see output/autopilot.log)"])
        host._cache_download_busy = True
        host._on_download_failed(host.download_failed[0])
        self.assertFalse(host._cache_download_busy)
        self.assertEqual(
            host._cache_status_lbl.text(),
            "Download error: download failed (see output/autopilot.log)",
        )
        self.assertEqual(self.box.critical.call_count, 1)
        host._on_download_failed("network down")
        self.assertEqual(host._cache_status_lbl.text(), "Download error: network down")
        self.assertEqual(self.box.critical.call_count, 2)
        self.assertEqual(host.rebuilt, ["mini"])

        # Without a catalog the prompt simply omits the archive size line.
        os.remove(os.path.join(self.maps_dir, "catalog.json"))
        self.box.question.return_value = QMessageBox.StandardButton.No
        host._cache_download_click()
        self.assertNotIn("Archive size", self.box.question.call_args.args[2])
        self.assertEqual(self.box.question.call_args.args[1], "Download Map")


class TestRoiTabCacheSignals(unittest.TestCase):
    """The full RoiTab wires cache/download signals to its slots."""

    def test_signal_emission_updates_tab_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            maps_dir = os.path.join(tmp, "data", "maps")
            os.makedirs(maps_dir)
            store = SimpleNamespace(
                data_maps_dir=maps_dir,
                catalog_artifacts=lambda _name: {},
                gray_sig=lambda _name=None: _SIG,
                available_maps=lambda: ["mini"],
            )
            rebuilt: list[str] = []
            box = _fake_message_box()
            with (
                patch.object(roi_cache, "PROJECT_ROOT", tmp),
                patch.object(roi_cache.locator, "get_store", return_value=store),
                patch.object(roi_cache.locator, "PREVIEW_SIZES", _PREVIEWS),
                patch.object(roi_cache, "QMessageBox", box),
            ):
                tab = RoiTab(
                    None,
                    AppConfig().to_dict(),
                    save_cfg_fn=lambda: None,
                    screen_cap_supplier=lambda: None,
                    loc_thread_supplier=lambda: None,
                    on_map_rebuilt=rebuilt.append,
                )
                self.assertIn("Not downloaded", tab._cache_status_lbl.text())

                tab._cache_rebuild_busy = True
                tab.sig_cache_progress.emit("Step 1/3")
                self.assertEqual(tab._cache_status_lbl.text(), "Step 1/3")
                tab.sig_cache_done.emit("mini")
                self.assertFalse(tab._cache_rebuild_busy)
                self.assertEqual(rebuilt, ["mini"])
                self.assertTrue(box.information.called)

                tab.sig_cache_failed.emit("broken")
                self.assertIn("Rebuild error: broken", tab._cache_status_lbl.text())
                self.assertTrue(box.critical.called)

                tab._cache_download_busy = True
                tab.sig_download_done.emit("mini")
                self.assertFalse(tab._cache_download_busy)
                self.assertEqual(rebuilt, ["mini", "mini"])
                box.critical.reset_mock()
                tab.sig_download_failed.emit("offline")
                self.assertIn("Download error: offline", tab._cache_status_lbl.text())
                self.assertTrue(box.critical.called)


if __name__ == "__main__":
    unittest.main()
