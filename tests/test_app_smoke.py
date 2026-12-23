"""Smoke tests that build the full main window with workers stubbed out."""

import os
import tempfile
import unittest
from unittest.mock import patch

from PySide6.QtCore import QRect, Qt
from PySide6.QtWidgets import QApplication

from autopilot.common.config import AppConfig, CaptureConfig
from tests.code_quality_harness import QT_APP  # noqa: F401


class TestAppSmoke(unittest.TestCase):
    def test_app_builds_with_unified_map_tab(self):
        from autopilot.ui.app import App
        from autopilot.vision.tracker import LiveLocator

        with (
            patch.object(LiveLocator, "start", lambda _self: None),
            patch.object(App, "_load_map_worker", lambda _self, _name: None),
            patch.object(App, "_save_cfg", lambda _self: None),
        ):
            app = App(AppConfig())
            try:
                # persistent sidebar with its own sections
                self.assertEqual(app.side_tabs.count(), 3)
                self.assertEqual(app.side_tabs.tabText(1), "Map")
                self.assertEqual(app.side_tabs.tabText(2), "Logs")
                self.assertEqual(app.side_stack.count(), 3)
                self.assertIs(app.side_stack.widget(1), app.map_tab)
                self.assertIs(app.side_stack.widget(2), app.logs_tab)
                self.assertIs(app.routes_tab, app.map_tab)
                self.assertIsNotNone(app._loc_thread)
                self.assertIsNotNone(app._hotkeys)
                self.assertIsNotNone(app._override_keys)
                # the map canvas fills the right pane, the live capture preview
                # stays in the Capture section
                self.assertTrue(app.right_pane.isAncestorOf(app.map_tab.map_widget))
                self.assertFalse(app.right_pane.isAncestorOf(app.roi_tab.diagnostics_card))
                self.assertTrue(app.roi_tab.isAncestorOf(app.roi_tab.diagnostics_card))
            finally:
                app.close()

    def test_app_remembers_the_window_geometry(self):
        from autopilot.ui.app import App
        from autopilot.vision.tracker import LiveLocator

        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "ui.json")
            AppConfig().save(target)

            with (
                patch.object(LiveLocator, "start", lambda _self: None),
                patch.object(App, "_load_map_worker", lambda _self, _name: None),
            ):
                app = App(AppConfig.load(target))
                app.setGeometry(123, 45, 900, 700)
                app.close()

            ui = AppConfig.load(target).ui
            self.assertEqual(
                (ui.window_x, ui.window_y, ui.window_w, ui.window_h),
                (123, 45, 900, 700),
            )

    def test_save_cfg_persists_the_live_window_geometry(self):
        """Geometry must reach disk on any save, not only a clean close.

        A crash or a forced kill after a preset load used to leave the window
        rect from the previous session on disk, so the next start ignored the
        position the user had moved the window to.
        """
        from autopilot.ui.app import App
        from autopilot.vision.tracker import LiveLocator

        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "ui.json")
            AppConfig().save(target)

            with (
                patch.object(LiveLocator, "start", lambda _self: None),
                patch.object(App, "_load_map_worker", lambda _self, _name: None),
            ):
                app = App(AppConfig.load(target))
                try:
                    app.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
                    app.show()
                    app.setGeometry(222, 111, 903, 702)
                    app._save_cfg()
                    ui = AppConfig.load(target).ui
                finally:
                    app.close()

            self.assertEqual(
                (ui.window_x, ui.window_y, ui.window_w, ui.window_h),
                (222, 111, 903, 702),
            )

    def test_offscreen_geometry_is_clamped_to_a_screen(self):
        from autopilot.ui.app import clamp_rect_to_screens

        app = QApplication.instance()
        assert isinstance(app, QApplication)
        rect = QRect(-30000, -30000, 900, 700)

        clamped = clamp_rect_to_screens(rect, app)

        screen = app.primaryScreen().availableGeometry()
        self.assertTrue(screen.intersects(clamped))
        self.assertGreaterEqual(clamped.width(), 400)
        self.assertGreaterEqual(clamped.height(), 300)

    def test_app_saves_to_the_loaded_config_path(self):
        from autopilot.ui.app import App
        from autopilot.vision import locator
        from autopilot.vision.tracker import LiveLocator

        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "custom.json")
            AppConfig(capture=CaptureConfig(fps=11)).save(target)
            cfg = AppConfig.load(target).to_dict()

            with (
                patch.object(LiveLocator, "start", lambda _self: None),
                patch.object(App, "_load_map_worker", lambda _self, _name: None),
            ):
                app = App(cfg)
                try:
                    self.assertEqual(locator.get_store().config_path(), os.path.abspath(target))
                    app.cfg["capture"]["fps"] = 17
                    app._save_cfg()
                finally:
                    app.close()
                    locator.get_store().set_config_path(None)

            self.assertEqual(AppConfig.load(target).capture.fps, 17)

    def test_save_keeps_foreign_config_changes(self):
        """A stale studio snapshot must not revert values written to disk.

        This is the two-instance / hand-edit case: the studio that did not make
        the change used to overwrite the whole file on Apply/close, so the
        change disappeared and the next start loaded the old defaults.
        """
        from autopilot.ui.app import App
        from autopilot.vision import locator
        from autopilot.vision.tracker import LiveLocator

        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "cfg.json")
            AppConfig().save(target)
            cfg = AppConfig.load(target).to_dict()

            with (
                patch.object(LiveLocator, "start", lambda _self: None),
                patch.object(App, "_load_map_worker", lambda _self, _name: None),
            ):
                app = App(cfg)
                try:
                    foreign = AppConfig.load(target)
                    foreign.locator.center_dy = 9.0
                    foreign.save(target)

                    app.cfg["navigator"]["yaw_gain"] = 0.7
                    app._save_cfg()
                finally:
                    app.close()
                    locator.get_store().set_config_path(None)

            saved = AppConfig.load(target)
            self.assertEqual(saved.locator.center_dy, 9.0)
            self.assertEqual(saved.navigator.yaw_gain, 0.7)

    def test_save_persists_app_cfg_only_changes(self):
        """Settings set on the validated model must reach the file too.

        `navigator.last_preset` is written only on app_cfg by the preset
        handlers; the save used to rebuild that block from the cfg dict, so the
        selection was silently lost on the next start.
        """
        from autopilot.ui.app import App
        from autopilot.vision import locator
        from autopilot.vision.tracker import LiveLocator

        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "cfg.json")
            AppConfig().save(target)
            cfg = AppConfig.load(target).to_dict()

            with (
                patch.object(LiveLocator, "start", lambda _self: None),
                patch.object(App, "_load_map_worker", lambda _self, _name: None),
            ):
                app = App(cfg)
                try:
                    app.app_cfg.navigator.last_preset = "route42"
                    app._save_cfg()
                finally:
                    app.close()
                    locator.get_store().set_config_path(None)

            self.assertEqual(AppConfig.load(target).navigator.last_preset, "route42")
