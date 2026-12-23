"""Tests for the Capture tab's live preview panels and update logic."""

from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace
from typing import Any

import numpy as np
from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from autopilot.ui.tabs.roi_diagnostics import (  # noqa: E402
    MAX_KP_DRAW,
    PreviewPanel,
    RoiDiagnosticsMixin,
)

_QT_APP = QApplication.instance() or QApplication([])


class TestPreviewPanel(unittest.TestCase):
    def test_sizing_hints_and_title_updates(self):
        panel = PreviewPanel("Capture", aspect=0.5, min_height=104, max_height=175)

        # Height follows the width, clamped to [min_height, max_height].
        self.assertEqual(panel.flow_height_for_width(0), 104)
        self.assertEqual(panel.flow_height_for_width(-50), 104)
        self.assertEqual(panel.flow_height_for_width(184), 104)  # 92 -> min
        self.assertEqual(panel.flow_height_for_width(300), 150)
        self.assertEqual(panel.flow_height_for_width(1000), 175)  # clamped to max
        self.assertEqual(panel.heightForWidth(300), 150)
        self.assertTrue(panel.hasHeightForWidth())

        # Size hints use the preferred and minimum widths.
        hint = panel.sizeHint()
        self.assertEqual(hint.width(), PreviewPanel.PREFERRED_WIDTH)
        self.assertEqual(hint.height(), panel.flow_height_for_width(PreviewPanel.PREFERRED_WIDTH))
        minimum = panel.minimumSizeHint()
        self.assertEqual(minimum.width(), PreviewPanel.MIN_WIDTH)
        self.assertEqual(minimum.height(), 104)

        panel.set_title("Capture (120×160) | 5 pts, 4 inl", "#7ce06a")
        self.assertEqual(panel.title_lbl.text(), "Capture (120×160) | 5 pts, 4 inl")
        style = panel.title_lbl.styleSheet()
        self.assertIn("color: #7ce06a;", style)
        self.assertIn("font-weight: bold", style)


class _DiagHost(RoiDiagnosticsMixin, QWidget):
    """Minimal widget host for the diagnostics mixin."""

    def __init__(self, loc: Any, cfg: dict[str, Any] | None = None) -> None:
        QWidget.__init__(self)
        self._loc = loc
        self.cfg: dict[str, Any] = cfg if cfg is not None else {}
        self.get_loc = lambda: self._loc


def _snapshot(**overrides: Any) -> tuple[Any, Any, Any, Any]:
    mm_gray = np.full((60, 80), 110, np.uint8)
    mm_bgr = np.full((60, 80, 3), 110, np.uint8)
    mask = np.zeros((60, 80), bool)
    mask[10:20, 10:20] = True
    latest: dict[str, Any] = {"diag": {"kp_pts": [[5, 5]], "inlier_pts": [[5, 5]]}}
    latest.update(overrides)
    return mm_gray, mm_bgr, mask, latest


class TestRoiDiagnosticsUpdate(unittest.TestCase):
    def _host(self, loc: Any, cfg: dict[str, Any] | None = None) -> _DiagHost:
        host = _DiagHost(loc, cfg)
        layout = QVBoxLayout(host)
        host._build_diagnostics_card(layout)
        return host

    def test_build_creates_panels_and_update_shows_placeholders(self):
        host = self._host(None)
        self.assertIsInstance(host.capture_panel, PreviewPanel)
        self.assertIsInstance(host.speed_panel, PreviewPanel)
        self.assertIs(host.preview_lbl, host.capture_panel.preview_lbl)
        self.assertIs(host.speed_preview_lbl, host.speed_panel.preview_lbl)
        self.assertEqual(host.capture_panel.title_lbl.text(), "Capture")
        self.assertEqual(host.speed_panel.title_lbl.text(), "Speed OCR")

        # No locator thread -> placeholder text instead of an empty frame.
        host.update_preview()
        self.assertIn("no frames", host.preview_lbl.text())
        self.assertIn("no capture thread", host.preview_lbl.text())
        self.assertEqual(host.speed_preview_lbl.text(), "—")
        self.assertIsInstance(host.preview_lbl, QLabel)
        self.assertEqual(MAX_KP_DRAW, 300)

        # A failing capture snapshot and an empty snapshot get their own reasons.
        def boom():
            raise RuntimeError("capture died")

        host._loc = SimpleNamespace(snapshot_debug=boom)
        host.update_preview()
        self.assertIn("capture unavailable", host.preview_lbl.text())

        host._loc = SimpleNamespace(snapshot_debug=lambda: (None, None, None, None))
        host.update_preview()
        self.assertIn("waiting for frames", host.preview_lbl.text())

        # Frames smaller than 4 px are ignored without touching the panels.
        _, _, _, latest = _snapshot()
        tiny = np.full((3, 3), 50, np.uint8)
        host._loc = SimpleNamespace(snapshot_debug=lambda: (tiny, None, None, latest))
        host.update_preview()
        self.assertEqual(host.capture_panel.title_lbl.text(), "Capture")
        self.assertTrue(host.preview_lbl.pixmap().isNull())

    def test_update_renders_capture_and_speed_states(self):
        # BGR frame, mask overlay, >MAX_KP_DRAW keypoints (subsampled) and a
        # successful speed OCR reading.
        kp_pts = [[float(i % 70), float(i % 50)] for i in range(MAX_KP_DRAW + 40)]
        speed_mask = np.zeros((24, 80), np.uint8)
        speed_mask[4:10, 10:40] = 255
        mm_gray, mm_bgr, mask, latest = _snapshot(
            speed_frame=np.full((24, 80), 30, np.uint8),
            speed_mask=speed_mask,
            speed_boxes=[(10, 4, 30, 6)],
            speed_ok=True,
            speed_kmh=42,
        )
        latest["diag"] = {"kp_pts": kp_pts, "inlier_pts": [[5, 5], [6, 6]]}
        loc = SimpleNamespace(snapshot_debug=lambda: (mm_gray, mm_bgr, mask, latest))
        host = self._host(loc, cfg={"locator": {"center_dx": 3, "center_dy": -2}})
        for lbl in (host.preview_lbl, host.speed_preview_lbl):
            lbl.setFixedSize(240, 180)

        host.update_preview()
        self.assertEqual(
            host.capture_panel.title_lbl.text(),
            f"Capture (80×60) | {MAX_KP_DRAW + 40} pts, 2 inl | mask 2.1%",
        )
        self.assertFalse(host.preview_lbl.pixmap().isNull())
        self.assertEqual(host.speed_panel.title_lbl.text(), "Speed OCR: 42 km/h")
        self.assertFalse(host.speed_preview_lbl.pixmap().isNull())

        # Gray-only frame (converted to BGR), no keypoints, failed speed OCR.
        _, _, _, latest = _snapshot(
            speed_frame=np.full((24, 80, 3), 30, np.uint8), speed_ok=False, speed_kmh=None
        )
        latest["diag"] = {"kp_pts": [], "inlier_pts": []}
        loc = SimpleNamespace(snapshot_debug=lambda: (mm_gray, None, None, latest))
        host = self._host(loc, cfg={"locator": {"center_dx": "bad", "center_dy": "worse"}})
        for lbl in (host.preview_lbl, host.speed_preview_lbl):
            lbl.setFixedSize(240, 180)

        host.update_preview()
        self.assertEqual(host.capture_panel.title_lbl.text(), "Capture (80×60) | 0 pts, 0 inl")
        self.assertFalse(host.preview_lbl.pixmap().isNull())
        self.assertEqual(host.speed_panel.title_lbl.text(), "Speed OCR: —")
        self.assertFalse(host.speed_preview_lbl.pixmap().isNull())

        # Without a speed frame: "waiting" when a speed ROI is configured,
        # "disabled" otherwise.
        _, mm_bgr3, mask, latest = _snapshot(speed_frame=None)
        loc = SimpleNamespace(snapshot_debug=lambda: (mm_gray, mm_bgr3, mask, latest))
        host = self._host(loc, cfg={"capture": {"speed_roi": [1, 2, 3, 4]}})
        host.preview_lbl.setFixedSize(240, 180)
        host.update_preview()
        self.assertEqual(host.speed_panel.title_lbl.text(), "Speed OCR: waiting")
        self.assertIn("waiting for the speed ROI", host.speed_preview_lbl.text())
        self.assertIn("mask 2.1%", host.capture_panel.title_lbl.text())

        host.cfg = {"capture": {}}
        host.update_preview()
        self.assertEqual(host.speed_panel.title_lbl.text(), "Speed OCR: disabled")
        self.assertIn("disabled", host.speed_preview_lbl.text())

        # A mask of another size is resized to the frame before overlay.
        small_mask = np.zeros((30, 40), bool)
        small_mask[:15, :20] = True
        loc = SimpleNamespace(snapshot_debug=lambda: (mm_gray, mm_bgr3, small_mask, latest))
        host = self._host(loc)
        host.preview_lbl.setFixedSize(240, 180)
        host.update_preview()
        self.assertIn("mask 25.0%", host.capture_panel.title_lbl.text())

        # A tiny label (scale <= 0.05) skips the resize and shows the full image.
        big_gray = np.full((500, 500), 110, np.uint8)
        _, _, _, big_latest = _snapshot()
        big_latest["diag"] = {"kp_pts": [], "inlier_pts": []}
        loc = SimpleNamespace(snapshot_debug=lambda: (big_gray, None, None, big_latest))
        host = self._host(loc)
        host.preview_lbl.setFixedSize(26, 26)  # lw = lh = 20 -> scale 0.04
        host.update_preview()
        pix = host.preview_lbl.pixmap()
        self.assertFalse(pix.isNull())
        self.assertEqual((pix.width(), pix.height()), (500, 500))
        self.assertEqual(host.capture_panel.title_lbl.text(), "Capture (500×500) | 0 pts, 0 inl")


if __name__ == "__main__":
    unittest.main()
