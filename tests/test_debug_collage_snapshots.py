"""Tests for debug snapshot edge cases: crop failures, mask resizing, pruning."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from autopilot.ui import debug_collage  # noqa: E402
from autopilot.ui.debug_collage import (  # noqa: E402
    build_debug_collage,
    render_map_crop,
    save_debug_snapshot,
)


def _synthetic_map(size: int = 128) -> np.ndarray:
    ys, xs = np.indices((size, size))
    img = ((ys * 3 + xs * 5) % 200 + 20).astype(np.uint8)
    img[size // 4 : size // 2, size // 4 : size // 2] = 220
    return img


def _pose() -> dict[str, float]:
    return {"map_x": 256.0, "map_y": 256.0, "th": 30.0, "s": 1.0, "inl": 12, "n_match": 24}


class TestCropAndCollageFallbacks(unittest.TestCase):
    def test_crop_and_collage_failures_return_none_or_placeholder(self):
        # render_map_crop(): missing map, empty map and unexpected errors -> None.
        with patch.object(debug_collage.locator, "load_global_map", side_effect=OSError("no map")):
            self.assertIsNone(render_map_crop(_pose()))

        with patch.object(
            debug_collage.locator, "load_global_map", return_value=np.empty((0, 0), np.uint8)
        ):
            self.assertIsNone(render_map_crop(_pose()))

        with (
            patch.object(debug_collage.locator, "load_global_map", return_value=_synthetic_map()),
            self.assertLogs("debug_collage", level="WARNING") as logs,
        ):
            self.assertIsNone(render_map_crop({"map_x": 10.0}))  # no map_y -> KeyError
        self.assertTrue(any("Failed to render map crop" in line for line in logs.output))

        # build_debug_collage(): only the raw gray-map copy fails, so the inner
        # fallback swaps in the raw crop panel and the collage still builds.
        mu = _synthetic_map()
        real_cvt = cv2.cvtColor

        def flaky_cvt(src: np.ndarray, code: int, *args, **kwargs):
            if src is mu and code == cv2.COLOR_GRAY2BGR:
                raise RuntimeError("gray copy failed")
            return real_cvt(src, code, *args, **kwargs)

        mm = np.full((60, 80), 100, np.uint8)
        with (
            patch.object(debug_collage.locator, "load_global_map", return_value=mu),
            patch.object(debug_collage.locator, "_mini_scale", return_value=2.0),
            patch.object(debug_collage.cv2, "cvtColor", side_effect=flaky_cvt),
        ):
            sheet = build_debug_collage(mm, None, None, _pose(), {"mode": "index"})
        self.assertEqual(sheet.ndim, 3)
        self.assertEqual(sheet.shape[2], 3)
        self.assertGreater(sheet.shape[0], 300)

        # When the map itself cannot be loaded at all, placeholder panels are
        # used and the collage still comes back.
        with (
            patch.object(debug_collage.locator, "load_global_map", side_effect=OSError("missing")),
            self.assertLogs("debug_collage", level="WARNING"),
        ):
            placeholder = build_debug_collage(mm, None, None, _pose(), {"mode": "index"})
        self.assertEqual(placeholder.shape[2], 3)


class TestSaveDebugSnapshotInternals(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_resizes_mismatched_mask_and_prunes_old_snapshots(self):
        # The snapshot overlay resizes a mask of another size to the frame.
        mm = np.full((60, 80), 90, np.uint8)
        mask = np.zeros((30, 40), bool)
        mask[5:15, 5:15] = True
        diag = {"mode": "index", "kp_pts": [(10, 10)], "inlier_pts": [(10, 10)]}
        # The collage itself expects a frame-sized mask, so stub it out to
        # isolate the snapshot's own mask-overlay resizing.
        fake_sheet = np.zeros((12, 12, 3), np.uint8)
        with patch.object(debug_collage, "build_debug_collage", return_value=fake_sheet):
            _sheet, snap_dir, parts = save_debug_snapshot(self.tmp.name, mm, None, mask, None, diag)

        self.assertIn("2_mask_overlay.png", parts)
        self.assertIn("state.json", parts)
        overlay = cv2.imread(os.path.join(snap_dir, "2_mask_overlay.png"))
        self.assertIsNotNone(overlay)
        assert overlay is not None
        self.assertEqual(overlay.shape[:2], (60, 80))
        # The resized mask region must differ from the untouched corner.
        self.assertFalse(np.array_equal(overlay[0, 0], overlay[20, 20]))

        # Old snapshot directories beyond max_history are pruned; other entries stay.
        out_dir = os.path.join(self.tmp.name, "snaps")
        os.makedirs(os.path.join(out_dir, "snapshot_20000101_000000_000"))
        os.makedirs(os.path.join(out_dir, "snapshot_20000101_000001_000"))
        os.makedirs(os.path.join(out_dir, "not_a_snapshot"))
        _sheet, latest_dir, _parts = save_debug_snapshot(
            out_dir, mm, None, None, None, {"mode": "index"}, max_history=2
        )

        remaining = sorted(os.listdir(out_dir))
        self.assertIn(os.path.basename(latest_dir), remaining)
        self.assertIn("not_a_snapshot", remaining)
        self.assertNotIn("snapshot_20000101_000000_000", remaining)
        self.assertEqual(len([d for d in remaining if d.startswith("snapshot_")]), 2)


if __name__ == "__main__":
    unittest.main()
