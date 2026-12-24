"""Unit test for SIFT minimap localization and cold start dark frame."""

import os
import sys
import unittest

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from autopilot.vision import locator
from autopilot.vision.locator import MapLocator


class TestLocalization(unittest.TestCase):
    def setUp(self):
        locator.set_map("zestafona")

    def test_dark_frame_cold_start(self):
        """Global pose cold start must locate the dark debug frame with valid inliers."""
        frame_path = os.path.join(ROOT, "output", "debug_fail_20260920_183159.png")
        if not os.path.exists(frame_path):
            self.skipTest(f"Reference frame not found: {frame_path}")

        mm = cv2.imread(frame_path, cv2.IMREAD_GRAYSCALE)
        self.assertIsNotNone(mm, "Failed to read reference frame")
        assert mm is not None

        mask = locator.make_mask()
        if mask.shape[:2] != mm.shape[:2]:
            mask = (
                cv2.resize(
                    mask.astype(np.uint8),
                    (mm.shape[1], mm.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                > 0
            )

        pose, diag = locator.global_pose(mm, mask, prev_xy=None, debug=True)

        self.assertIsNotNone(
            pose, f"Localization failed: {diag.get('reject')} - {diag.get('detail')}"
        )
        assert pose is not None
        self.assertGreaterEqual(pose.get("inl", 0), 10, "Inlier count below expected threshold")

        # Known ground truth coordinates for this frame: (14897, 14342)
        exp_x, exp_y = 14897.2, 14342.2
        self.assertAlmostEqual(float(pose["map_x"]), exp_x, delta=3.0)
        self.assertAlmostEqual(float(pose["map_y"]), exp_y, delta=3.0)

    def test_synthetic_minimap_localization(self):
        """Synthetic minimap crop from global map must localize with high inliers."""
        maps_dir = os.path.join(ROOT, "data", "maps")
        artifacts = ("zestafona_mu.npy", "zestafona_feat.npz")
        if not all(os.path.exists(os.path.join(maps_dir, f)) for f in artifacts):
            self.skipTest(
                "zestafona map artifacts are not downloaded (run tools/download_map.py zestafona)"
            )
        mu = locator.load_global_map()
        cy, cx = 6752, 5472

        rh, rw = 160, 194

        win, _ = locator._crop_win(mu, cy, cx, rh, rw)
        mask = locator.make_mask()
        if mask.shape[:2] != win.shape[:2]:
            mask = (
                cv2.resize(
                    mask.astype(np.uint8),
                    (win.shape[1], win.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                > 0
            )

        pose, diag = locator.global_pose(win, mask, prev_xy=None, debug=True)
        self.assertIsNotNone(pose, f"Synthetic localization failed: {diag.get('reject')}")
        assert pose is not None
        self.assertGreaterEqual(pose.get("inl", 0), 15)

    def test_player_center_calibration_follows_the_pose_rotation(self):
        """The calibration offset must be applied before the pose rotation.

        A player marker that sits off the ROI midpoint maps to a world offset
        that turns with the heading; applying it in frame coordinates is what
        cancels the circular drift of the reported position while turning.
        """

        class _Store:
            def __init__(self, dx: float, dy: float) -> None:
                self._cfg = {"center_dx": dx, "center_dy": dy}

            def loc_cfg(self) -> dict[str, float]:
                return self._cfg

        engine = MapLocator.__new__(MapLocator)
        mm = np.zeros((100, 200), np.uint8)

        engine.store = _Store(0.0, 0.0)
        x0, y0 = engine._mm_center_to_map(dict(s=1.0, th=0.0, t=(0.0, 0.0)), mm)
        self.assertAlmostEqual(x0, 100.0)
        self.assertAlmostEqual(y0, 50.0)

        engine.store = _Store(10.0, 0.0)
        x90, y90 = engine._mm_center_to_map(dict(s=1.0, th=90.0, t=(0.0, 0.0)), mm)
        self.assertAlmostEqual(x90, -50.0)
        self.assertAlmostEqual(y90, 110.0)


if __name__ == "__main__":
    unittest.main()
