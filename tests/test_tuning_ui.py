"""Validation tests for the tuning panel and its parameter tooltips.

Tuning values are typed into the real Map tab widgets and applied through the
production handlers; config writes are stubbed so the repository config.json
is never touched.
"""

import unittest
from typing import Any

from autopilot.common.config import AppConfig
from autopilot.ui.tabs.map_tab import MapTab
from autopilot.ui.tabs.roi_tab import RoiTab
from tests.code_quality_harness import QT_APP  # noqa: F401


class TestTuningValidation(unittest.TestCase):
    def setUp(self):
        self.cfg = AppConfig()
        self.saved = 0
        self.tab = MapTab(
            None,
            self.cfg,
            save_cfg_fn=self._on_save,
            loc_thread_supplier=lambda: None,
            app_cfg=self.cfg,
        )

    def _on_save(self):
        self.saved += 1

    def test_typed_values_are_applied_after_validation(self):
        self.tab.tune_inputs["ratio_local"].setText("1.5")
        self.tab.apply_tune()
        self.assertIn("Invalid TRACK ratio", self.tab.tune_status.text())
        self.assertEqual(self.tab.cfg["locator"]["ratio_local"], 0.85)
        self.assertEqual(self.saved, 0)

        self.tab.tune_inputs["ratio_local"].setText("0.85")
        self.tab.tune_inputs["track_radius"].setText("-10")
        self.tab.apply_tune()
        self.assertIn("Invalid TRACK rad", self.tab.tune_status.text())
        self.assertEqual(self.saved, 0)

        self.tab.tune_inputs["track_radius"].setText("900")
        self.tab.apply_tune()
        self.assertIn("applied", self.tab.tune_status.text())
        self.assertEqual(self.tab.cfg["locator"]["track_radius"], 900)
        self.assertEqual(self.tab.tune_vars["track_radius"].get(), "900")
        self.assertEqual(self.saved, 1)

    def test_fps_field_applies_and_validates(self):
        self.tab.fps_input.setText("30")
        self.tab.apply_tune()

        self.assertIn("applied", self.tab.tune_status.text())
        self.assertEqual(self.tab.cfg["capture"]["fps"], 30)
        self.assertEqual(self.tab.app_cfg.capture.fps, 30)
        self.assertEqual(self.tab.fps_var.get(), "30")

        self.tab.fps_input.setText("999")
        self.tab.apply_tune()
        self.assertIn("Invalid fps", self.tab.tune_status.text())
        self.assertEqual(self.tab.cfg["capture"]["fps"], 30)

    def test_engine_choice_applies_live_and_saves(self):
        self.assertEqual(self.tab.cfg["locator"].get("engine", "hybrid"), "hybrid")
        self.assertEqual(self.tab.engine_combo.currentText(), "hybrid")

        self.tab._engine_changed("hybrid")

        self.assertEqual(self.tab.cfg["locator"]["engine"], "hybrid")
        self.assertEqual(self.tab.app_cfg.locator.engine, "hybrid")
        self.assertEqual(self.saved, 1)
        self.assertIn("engine: hybrid", self.tab.tune_status.text())

    def test_reset_restores_schema_defaults(self):
        self.tab.tune_inputs["ratio_local"].setText("0.5")
        self.tab.tune_inputs["corner_lat_g"].setText("0.9")
        self.tab.apply_tune()
        self.assertEqual(self.tab.cfg["locator"]["ratio_local"], 0.5)
        self.assertEqual(self.tab.cfg["navigator"]["corner_lat_g"], 0.9)

        self.tab.reset_tune()
        self.assertEqual(self.tab.cfg["locator"]["ratio_local"], 0.85)
        self.assertEqual(self.tab.tune_inputs["ratio_local"].text(), "0.85")
        self.assertEqual(self.tab.tune_vars["ratio_local"].get(), "0.85")
        self.assertEqual(self.tab.cfg["navigator"]["corner_lat_g"], 0.35)
        self.assertEqual(self.tab.cfg["navigator"]["yaw_gain"], 1.0)

    def test_vehicle_tuning_applies_live_to_the_driver(self):
        class _FakeDriver:
            def __init__(self) -> None:
                self.applied: list[object] = []

            def apply_vehicle_tuning(self, cfg) -> None:
                self.applied.append(cfg)

        driver: Any = _FakeDriver()
        self.tab.driver = driver

        self.tab.tune_inputs["yaw_gain"].setText("0.7")
        self.tab.tune_inputs["corner_lat_g"].setText("0.5")
        self.tab.tune_inputs["corner_min_kmh"].setText("20")
        self.tab.apply_tune()

        self.assertIn("applied", self.tab.tune_status.text())
        self.assertEqual(self.tab.cfg["navigator"]["yaw_gain"], 0.7)
        self.assertEqual(self.tab.cfg["navigator"]["corner_lat_g"], 0.5)
        self.assertAlmostEqual(self.tab.app_cfg.navigator.corner_lat_g, 0.5, delta=1e-9)
        self.assertEqual(len(driver.applied), 1)

    def test_vehicle_tuning_rejects_out_of_range(self):
        self.tab.tune_inputs["corner_lat_g"].setText("5.0")
        self.tab.apply_tune()

        self.assertIn("Invalid VEH lat g", self.tab.tune_status.text())
        self.assertEqual(self.saved, 0)

    def test_corridor_values_apply_and_validate(self):
        self.tab.tune_inputs["xte_m"].setText("6")
        self.tab.tune_inputs["xte_outer_m"].setText("15")
        self.tab.tune_inputs["steer_look_s"].setText("1.2")
        self.tab.tune_inputs["settle_s"].setText("0.5")
        self.tab.apply_tune()

        self.assertIn("applied", self.tab.tune_status.text())
        self.assertEqual(self.tab.cfg["navigator"]["xte_m"], 6)
        self.assertEqual(self.tab.cfg["navigator"]["xte_outer_m"], 15)
        self.assertEqual(self.tab.cfg["navigator"]["steer_look_s"], 1.2)
        self.assertEqual(self.tab.cfg["navigator"]["settle_s"], 0.5)

        self.tab.tune_inputs["xte_outer_m"].setText("5")
        self.tab.apply_tune()

        self.assertIn("Invalid CEN ref", self.tab.tune_status.text())

    def test_corner_window_requires_max_above_min(self):
        self.tab.tune_inputs["corner_min_kmh"].setText("12")
        self.tab.tune_inputs["corner_max_kmh"].setText("25")
        self.tab.apply_tune()

        self.assertIn("applied", self.tab.tune_status.text())
        self.assertEqual(self.tab.cfg["navigator"]["corner_max_kmh"], 25)

        self.tab.tune_inputs["corner_max_kmh"].setText("10")
        self.tab.apply_tune()

        self.assertIn("Invalid VEH max km/h", self.tab.tune_status.text())


class TestParameterTooltips(unittest.TestCase):
    """Every tunable control explains itself and its direction of change."""

    DIRECTION_WORDS = ("lower", "higher", "increase", "decrease")

    def _assert_effect_tip(self, key: str, tip: str) -> None:
        self.assertTrue(tip.strip(), f"{key}: no hover text")
        self.assertTrue(
            any(word in tip for word in self.DIRECTION_WORDS),
            f"{key}: hover text does not say what changing the value does",
        )

    def test_tuning_fields_explain_themselves_on_hover(self):
        cfg = AppConfig()
        tab = MapTab(
            None,
            cfg,
            save_cfg_fn=lambda: None,
            loc_thread_supplier=lambda: None,
            app_cfg=cfg,
        )
        self.assertGreaterEqual(len(tab.tune_inputs), 30)
        for key, inp in tab.tune_inputs.items():
            self._assert_effect_tip(key, inp.toolTip())

    def test_capture_fields_explain_themselves_on_hover(self):
        cfg = AppConfig().to_dict()
        tab = RoiTab(
            None,
            cfg,
            save_cfg_fn=lambda: None,
            screen_cap_supplier=lambda: None,
            loc_thread_supplier=lambda: None,
        )
        self.assertEqual(len(tab.coord_inputs), 4)
        for group in (tab.coord_inputs, tab.center_inputs, tab.speed_inputs):
            for key, inp in group.items():
                self._assert_effect_tip(key, inp.toolTip())
