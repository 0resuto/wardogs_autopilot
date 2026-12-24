"""Route-editing and preset-startup tests driven through the real Map tab."""

import tempfile
import unittest
from typing import Any, cast
from unittest.mock import patch

from autopilot.common.config import AppConfig
from autopilot.navigation.follow import FollowDriver
from autopilot.ui.presets import PresetManager
from autopilot.ui.tabs.map_tab import MapTab
from tests.code_quality_harness import QT_APP  # noqa: F401


class TestRouteEditor(unittest.TestCase):
    def setUp(self):
        self.cfg = AppConfig()
        self.tab = MapTab(
            None,
            self.cfg,
            save_cfg_fn=lambda: None,
            loc_thread_supplier=lambda: None,
            app_cfg=self.cfg,
        )
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tab.preset_mgr = PresetManager(self._tmp.name, subdir="presets")
        self.tab.p_sel.clear()

    def test_apply_saves_to_the_selected_preset(self):
        mgr = self.tab.preset_mgr
        mgr.save_preset("r1", [])
        self.tab.p_sel.addItem("r1")
        self.tab.route_pts = [[1.0, 1.0]]

        self.tab._edit_btn.click()
        self.tab.route_pts = [[1.0, 1.0], [3.0, 3.0]]
        self.tab._apply_btn.click()

        self.assertEqual(mgr.load_preset("r1"), [[1.0, 1.0], [3.0, 3.0]])

    def test_route_controls_lock_while_driving(self):
        self.assertTrue(self.tab.p_sel.isEnabled())

        self.tab.driver = cast(FollowDriver, object())
        self.tab._set_follow_state(True)

        self.assertFalse(self.tab.p_sel.isEnabled())
        self.assertFalse(self.tab._edit_btn.isEnabled())

        self.tab.driver = None
        self.tab._set_follow_state(False)

        self.assertTrue(self.tab.p_sel.isEnabled())
        self.assertTrue(self.tab._edit_btn.isEnabled())

    def test_follow_refuses_while_editing(self):
        self.tab._edit_btn.click()

        self.tab.follow_toggle(silent=True)

        self.assertIsNone(self.tab.driver)
        self.assertIn("Finish editing", self.tab.routes_status.text())

    def test_reverse_is_refused_while_editing(self):
        self.tab.route_pts = [[0.0, 0.0], [1.0, 0.0]]
        self.tab._edit_btn.click()

        self.tab.routes_invert()

        self.assertEqual(self.tab.route_pts, [[0.0, 0.0], [1.0, 0.0]])
        self.assertIn("Finish editing", self.tab.routes_status.text())

    def test_editing_is_gated_by_the_edit_button(self):
        self.assertFalse(self.tab.map_widget.view._route_edit_mode)
        self.assertFalse(self.tab._edit_btn.isHidden())
        self.assertTrue(self.tab._apply_btn.isHidden())

        self.tab._edit_btn.click()

        self.assertTrue(self.tab.map_widget.view._route_edit_mode)
        self.assertTrue(self.tab._edit_btn.isHidden())
        self.assertFalse(self.tab._apply_btn.isHidden())
        self.assertFalse(self.tab._cancel_btn.isHidden())
        self.assertFalse(self.tab.p_sel.isEnabled())

        self.tab._apply_btn.click()

        self.assertFalse(self.tab.map_widget.view._route_edit_mode)
        self.assertFalse(self.tab._edit_btn.isHidden())
        self.assertTrue(self.tab._apply_btn.isHidden())
        self.assertTrue(self.tab.p_sel.isEnabled())

    def test_cancel_restores_the_route(self):
        self.tab.route_pts = [[10.0, 10.0], [20.0, 20.0]]

        self.tab._edit_btn.click()
        self.tab.route_pts = [[50.0, 50.0]]
        self.tab._cancel_btn.click()

        self.assertEqual(self.tab.route_pts, [[10.0, 10.0], [20.0, 20.0]])

    def test_apply_keeps_the_edited_route(self):
        self.tab.route_pts = [[10.0, 10.0]]

        self.tab._edit_btn.click()
        self.tab.route_pts = [[10.0, 10.0], [30.0, 30.0]]
        self.tab._apply_btn.click()

        self.assertEqual(self.tab.route_pts, [[10.0, 10.0], [30.0, 30.0]])

    def test_route_new_keeps_the_current_route_when_saving_fails(self):
        self.tab.route_pts = [[1.0, 1.0], [2.0, 2.0]]

        with (
            patch.object(self.tab, "_ask_preset_name", return_value="fresh"),
            patch.object(self.tab, "_save_route_to_preset", return_value=False),
        ):
            self.tab.route_new()

        self.assertEqual(self.tab.route_pts, [[1.0, 1.0], [2.0, 2.0]])

    def test_route_new_saves_empty_points_and_enters_edit_mode(self):
        self.tab.route_pts = [[1.0, 1.0]]
        saved: dict[str, Any] = {}

        def save(name: str) -> bool:
            saved["name"] = name
            saved["pts"] = list(self.tab.route_pts)
            return True

        with (
            patch.object(self.tab, "_ask_preset_name", return_value="fresh"),
            patch.object(self.tab, "_save_route_to_preset", side_effect=save),
        ):
            self.tab.route_new()

        self.assertEqual(saved["name"], "fresh")
        self.assertEqual(saved["pts"], [])
        self.assertEqual(self.tab.route_pts, [])
        self.assertTrue(self.tab.map_widget.view._route_edit_mode)
        self.assertTrue(self.tab._edit_btn.isHidden())


class TestPresetStartup(unittest.TestCase):
    def test_reload_selects_and_loads_the_last_preset(self):
        cfg = AppConfig()
        tab = MapTab(
            None,
            cfg,
            save_cfg_fn=lambda: None,
            loc_thread_supplier=lambda: None,
            app_cfg=cfg,
        )
        names = tab.preset_mgr.list_presets()
        if not names:
            self.skipTest("no presets in the repository")
        name = names[-1]

        cfg.navigator.last_preset = name
        tab.route_pts = []
        tab.preset_reload()

        self.assertEqual(tab.p_sel.currentText(), name)
        self.assertEqual(tab.route_pts, tab.preset_mgr.load_preset(name))

    def test_combo_selection_loads_and_remembers_the_preset(self):
        cfg = AppConfig()
        tab = MapTab(
            None,
            cfg,
            save_cfg_fn=lambda: None,
            loc_thread_supplier=lambda: None,
            app_cfg=cfg,
        )
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        mgr = PresetManager(tmp.name, subdir="presets")
        mgr.save_preset("a", [[1.0, 1.0]])
        mgr.save_preset("b", [[2.0, 2.0], [3.0, 3.0]])

        with patch("autopilot.ui.tabs.map_presets.PresetManager", lambda *a, **k: mgr):
            tab.route_pts = []
            tab.preset_reload()
            self.assertEqual(tab.p_sel.currentText(), "a")
            self.assertEqual(tab.route_pts, [[1.0, 1.0]])

            tab.p_sel.setCurrentText("b")

        self.assertEqual(tab.route_pts, [[2.0, 2.0], [3.0, 3.0]])
        self.assertEqual(tab.app_cfg.navigator.last_preset, "b")
        self.assertEqual(tab.cfg["navigator"]["last_preset"], "b")

    def test_preset_selection_updates_both_config_views(self):
        cfg = AppConfig()
        tab = MapTab(
            None,
            cfg,
            save_cfg_fn=lambda: None,
            loc_thread_supplier=lambda: None,
            app_cfg=cfg,
        )
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tab.preset_mgr = PresetManager(tmp.name, subdir="presets")
        tab.preset_mgr.save_preset("p1", [[1.0, 2.0]])
        tab.p_sel.clear()
        tab.p_sel.addItem("p1")
        tab.p_sel.setCurrentText("p1")

        tab.preset_load_sel()

        self.assertEqual(tab.cfg["navigator"]["last_preset"], "p1")
        self.assertEqual(tab.app_cfg.navigator.last_preset, "p1")

    def test_save_as_writes_the_route_under_the_asked_name(self):
        cfg = AppConfig()
        tab = MapTab(
            None,
            cfg,
            save_cfg_fn=lambda: None,
            loc_thread_supplier=lambda: None,
            app_cfg=cfg,
        )
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        mgr = tab.preset_mgr = PresetManager(tmp.name, subdir="presets")
        tab.p_sel.clear()
        tab.route_pts = [[5.0, 6.0], [7.0, 8.0]]

        with patch.object(tab, "_ask_preset_name", return_value="route_x"):
            tab.preset_save()

        self.assertEqual(mgr.load_preset("route_x"), [[5.0, 6.0], [7.0, 8.0]])

    def test_invert_refuses_while_driving(self):
        cfg = AppConfig()
        tab = MapTab(
            None,
            cfg,
            save_cfg_fn=lambda: None,
            loc_thread_supplier=lambda: None,
            app_cfg=cfg,
        )
        tab.route_pts = [[0.0, 0.0], [10.0, 0.0]]
        tab.driver = cast(FollowDriver, object())

        tab.routes_invert(silent=True)

        self.assertEqual(tab.route_pts, [[0.0, 0.0], [10.0, 0.0]])
        self.assertIn("Stop the autopilot", tab.routes_status.text())
