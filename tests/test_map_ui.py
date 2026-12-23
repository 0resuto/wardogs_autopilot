"""Map tab state tests: scale display, empty states, presets, downloads, logs."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from autopilot.common.config import AppConfig
from autopilot.ui import theme
from autopilot.ui.presets import PresetManager
from autopilot.ui.tabs.map_tab import MapTab
from autopilot.vision import locator
from tests.code_quality_harness import QT_APP  # noqa: F401


class TestMapScaleDisplay(unittest.TestCase):
    @staticmethod
    def _tab(store: Any) -> MapTab:
        return MapTab(
            None,
            AppConfig(),
            save_cfg_fn=lambda: None,
            loc_thread_supplier=lambda: None,
            map_store_supplier=lambda: store,
            map_name_supplier=lambda: "zestafona",
        )

    def test_route_length_uses_catalog_scale(self):
        class _Store:
            def px_per_m(self, name: str) -> float:
                return 2.0

        tab = self._tab(_Store())
        self.assertAlmostEqual(tab._map_px_per_m(), 2.0, delta=1e-9)

        tab.route_pts = [[0.0, 0.0], [200.0, 0.0]]
        self.assertIn("100 m", tab.routes_status.text())

    def test_route_length_falls_back_without_catalog_scale(self):
        tab = self._tab(object())

        self.assertEqual(tab._map_px_per_m(), 0.0)

        tab.route_pts = [[0.0, 0.0], [200.0, 0.0]]
        self.assertIn("100 m", tab.routes_status.text())

    def test_route_eta_uses_the_corner_planner(self):
        class _Store:
            def px_per_m(self, name: str) -> float:
                return 2.0

        tab = self._tab(_Store())
        tab.route_pts = [[0.0, 0.0], [400.0, 0.0], [400.0, 400.0]]

        self.assertIn("planned", tab.routes_status.text())


class TestMapEmptyState(unittest.TestCase):
    def test_notice_reports_missing_assets_and_hides_when_ready(self):
        with tempfile.TemporaryDirectory() as tmp:

            class _Store:
                data_maps_dir = tmp

            tab = MapTab(
                None,
                AppConfig(),
                save_cfg_fn=lambda: None,
                loc_thread_supplier=lambda: None,
                map_store_supplier=lambda: _Store(),
                map_name_supplier=lambda: "zestafona",
            )

            self.assertFalse(tab._map_notice.isHidden())
            self.assertIn("not downloaded", tab._map_notice_lbl.text())

            for suffix in ("mu.npy", "feat.npz", "preview_16384.npy"):
                with open(os.path.join(tmp, f"zestafona_{suffix}"), "wb") as fh:
                    fh.write(b"x")
            tab.map_loaded()

            self.assertTrue(tab._map_notice.isHidden())

    def test_map_asset_state_distinguishes_missing_and_no_index(self):
        with tempfile.TemporaryDirectory() as tmp:

            class _Store:
                data_maps_dir = tmp

            tab = MapTab(
                None,
                AppConfig(),
                save_cfg_fn=lambda: None,
                loc_thread_supplier=lambda: None,
                map_store_supplier=lambda: _Store(),
                map_name_supplier=lambda: "zestafona",
            )
            self.assertEqual(tab.map_asset_state(), "missing")

            for suffix in ("mu.npy", "preview_16384.npy"):
                with open(os.path.join(tmp, f"zestafona_{suffix}"), "wb") as fh:
                    fh.write(b"x")
            self.assertEqual(tab.map_asset_state(), "no_index")

            with open(os.path.join(tmp, "zestafona_feat.npz"), "wb") as fh:
                fh.write(b"x")
            self.assertEqual(tab.map_asset_state(), "ok")


class TestPresetSanitization(unittest.TestCase):
    def test_traversal_is_neutralized(self):
        manager = PresetManager()
        path = manager.preset_path("../../etc/passwd")
        self.assertEqual(os.path.dirname(path), str(manager.presets_dir))
        self.assertEqual(os.path.basename(path), "passwd.json")


class TestLocatorMapSwitch(unittest.TestCase):
    def test_set_map_switches_and_invalidates_caches(self):
        locator.set_map("zestafona")
        self.assertEqual(locator.map_name(), "zestafona")

        locator.set_map("bakurani")
        self.assertEqual(locator.map_name(), "bakurani")
        self.assertIsNone(locator.get_store()._g["mu"])

        locator.set_map("zestafona")
        self.assertEqual(locator.map_name(), "zestafona")


class TestMapDownloadUi(unittest.TestCase):
    def _app(self):
        from autopilot.ui.app import App
        from autopilot.vision.tracker import LiveLocator

        with (
            patch.object(LiveLocator, "start", lambda _self: None),
            patch.object(App, "_load_map_worker", lambda _self, _name: None),
            patch.object(App, "_save_cfg", lambda _self: None),
        ):
            return App(AppConfig())

    def test_download_button_follows_cache_status(self):
        app = self._app()
        try:
            with patch.object(
                app.roi_tab,
                "_get_map_cache_status",
                lambda _n: ("Not downloaded: run python tools/download_map.py x", theme.RED),
            ):
                app.roi_tab.cache_status_refresh()
                self.assertTrue(app.roi_tab._cache_download_btn.isEnabled())

            with patch.object(
                app.roi_tab, "_get_map_cache_status", lambda _n: ("Ready: mu OK", theme.GREEN)
            ):
                app.roi_tab.cache_status_refresh()
                self.assertFalse(app.roi_tab._cache_download_btn.isEnabled())
        finally:
            app.close()

    def test_hardware_indicator_reflects_the_port(self):
        from autopilot.ui import app as app_mod

        app = self._app()
        try:
            with patch.object(
                app_mod.list_ports, "comports", lambda: [SimpleNamespace(device="COM6")]
            ):
                app._update_hw_status()
            self.assertIn("COM6", app._status_hw.text())
            self.assertIn("●", app._status_hw.text())
            self.assertEqual(app._status_hw.property("state"), "green")

            with patch.object(app_mod.list_ports, "comports", lambda: []):
                app._update_hw_status()
            self.assertIn("○", app._status_hw.text())
            self.assertEqual(app._status_hw.property("state"), "off")
        finally:
            app.close()

    def test_preset_menu_exposes_the_actions(self):
        app = self._app()
        try:
            menu = app.map_tab._preset_menu_btn.menu()
            assert menu is not None
            texts = [a.text() for a in menu.actions() if not a.isSeparator()]
            self.assertEqual(
                texts,
                ["Load preset", "Save As…", "New route…", "Delete preset", "Reload list"],
            )
        finally:
            app.close()

    def test_capture_panels_show_placeholders_without_frames(self):
        app = self._app()
        try:
            app.roi_tab.get_loc = lambda: None
            app.roi_tab.update_preview()
            self.assertIn("no frames", app.roi_tab.preview_lbl.text())
        finally:
            app.close()

    def test_download_worker_reports_success_and_failure(self):
        from autopilot.ui.tabs import roi_cache as roi_cache_mod
        from autopilot.vision import asset_sync

        app = self._app()
        try:
            app.roi_tab.on_map_rebuilt = None  # keep the test off the map reload thread
            done: list[str] = []
            failed: list[str] = []
            app.roi_tab.sig_download_done.connect(done.append)
            app.roi_tab.sig_download_failed.connect(failed.append)

            with (
                patch.object(asset_sync, "download_map", lambda *_a, **_k: True),
                patch.object(roi_cache_mod.QMessageBox, "information", lambda *_a, **_k: None),
            ):
                app.roi_tab._cache_download_worker("zestafona", {"repo": "x/y", "tag": "v"})

            self.assertEqual(done, ["zestafona"])
            self.assertFalse(app.roi_tab._cache_download_busy)

            with (
                patch.object(asset_sync, "download_map", lambda *_a, **_k: False),
                patch.object(roi_cache_mod.QMessageBox, "critical", lambda *_a, **_k: None),
            ):
                app.roi_tab._cache_download_worker("zestafona", {"repo": "x/y", "tag": "v"})

            self.assertEqual(len(failed), 1)
            self.assertFalse(app.roi_tab._cache_download_busy)
        finally:
            app.close()


class _FakeLogsSection:
    """Stand-in for the Logs section when the Map tab is wired on its own."""

    def __init__(self, nav_log: bool = False) -> None:
        self.nav_log = nav_log
        self.rejects: list[str] = []
        self.stop_calls = 0

    def nav_log_enabled(self) -> bool:
        return self.nav_log

    def set_last_reject(self, text: str) -> None:
        self.rejects.append(text)

    def stop_manual_record(self) -> None:
        self.stop_calls += 1


class TestMapDelegatesLogging(unittest.TestCase):
    @staticmethod
    def _tab(logs: _FakeLogsSection, cfg: AppConfig) -> MapTab:
        return MapTab(
            None,
            cfg,
            save_cfg_fn=lambda: None,
            loc_thread_supplier=lambda: None,
            logs_supplier=lambda: logs,
            app_cfg=cfg,
        )

    def test_nav_log_state_comes_from_the_logs_section(self):
        cfg = AppConfig()
        cfg.navigator.debug = False
        self.assertTrue(self._tab(_FakeLogsSection(nav_log=True), cfg)._nav_log_enabled())

        cfg.navigator.debug = True
        self.assertFalse(self._tab(_FakeLogsSection(nav_log=False), cfg)._nav_log_enabled())

    def test_nav_log_falls_back_to_the_config_without_the_logs_section(self):
        cfg = AppConfig()
        cfg.navigator.debug = True
        tab = MapTab(
            None,
            cfg,
            save_cfg_fn=lambda: None,
            loc_thread_supplier=lambda: None,
            app_cfg=cfg,
        )

        self.assertTrue(tab._nav_log_enabled())

    def test_reject_reason_is_forwarded_to_the_logs_section(self):
        logs = _FakeLogsSection()
        tab = self._tab(logs, AppConfig())

        tab.update_loc(
            {
                "pose": {"th": 90.0, "s": 1.0, "inl": 5},
                "map_px": [10.0, 20.0],
                "diag": {"reject": "vote_reject", "detail": "d" * 80},
            }
        )

        self.assertEqual(logs.rejects, ["vote_reject: " + "d" * 50])

        tab.update_loc({"pose": {"th": 0.0, "s": 0.0}, "map_px": [1.0, 1.0], "diag": {}})
        self.assertEqual(len(logs.rejects), 1)

    def test_follow_start_stops_the_manual_recorder_of_the_logs_section(self):
        logs = _FakeLogsSection()
        tab = self._tab(logs, AppConfig())
        tab.route_pts = [[0.0, 0.0], [100.0, 0.0]]

        with (
            patch.object(tab, "_make_kb", lambda _port: object()),
            patch("autopilot.navigation.follow.FollowDriver.start", lambda _self: None),
            patch("autopilot.navigation.follow.FollowDriver.stop", lambda _self: None),
        ):
            tab.follow_toggle(silent=True)
            self.assertEqual(logs.stop_calls, 1)
            self.assertIsNotNone(tab.driver)
            tab.emergency_stop()
