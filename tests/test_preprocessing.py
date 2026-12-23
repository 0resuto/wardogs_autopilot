"""Unit tests for minimap preprocessing helpers on small synthetic arrays."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from autopilot.vision import preprocessing  # noqa: E402


class TestMasksNormalizationAndGray(unittest.TestCase):
    def test_make_mask_norm8_and_bgr_to_gray_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "mask.png")
            mask = np.zeros((8, 8), np.uint8)
            mask[2:6, 3:5] = 255
            self.assertTrue(cv2.imwrite(path, mask))

            loaded = preprocessing.make_mask(path)

        self.assertEqual(loaded.dtype, np.bool_)
        self.assertEqual(loaded.shape, (8, 8))
        self.assertEqual(int(loaded.sum()), 8)
        self.assertTrue(loaded[2, 3])
        self.assertFalse(loaded[0, 0])

        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(OSError):
            preprocessing.make_mask(os.path.join(tmp, "missing.png"))

        # norm8 stretches the 2..98 percentile range to uint8.
        values = np.arange(100, dtype=np.uint8).reshape(10, 10)
        out = preprocessing.norm8(values)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(int(out[0, 0]), 0)
        self.assertEqual(int(out[9, 9]), 255)
        self.assertGreater(int(out[5, 0]), int(out[4, 0]))

        # A constant image becomes zeros instead of dividing by zero.
        flat = preprocessing.norm8(np.full((6, 6), 77, np.uint8))
        self.assertEqual(flat.dtype, np.uint8)
        self.assertEqual(int(flat.max()), 0)

        # bgr_to_gray(): palette modes, luma equivalence to OpenCV, gamma lift.
        bgr = np.array([[[10, 100, 200]]], np.uint8)  # B=10, G=100, R=200

        # equal: (B + G + R) / 3 = 103.33
        equal = preprocessing.bgr_to_gray(bgr, conv="equal")
        self.assertEqual(equal.dtype, np.uint8)
        self.assertEqual(int(equal[0, 0]), 103)

        # desat: R*0.3 + G*0.59 + B*0.11 = 120.1
        desat = preprocessing.bgr_to_gray(bgr, conv="desat")
        self.assertEqual(int(desat[0, 0]), 120)

        # bt709: R*0.2126 + G*0.7152 + B*0.0722 = 114.76
        bt709 = preprocessing.bgr_to_gray(bgr, conv="bt709")
        self.assertEqual(int(bt709[0, 0]), 114)

        # Default "luma" matches OpenCV's BGR2GRAY for arbitrary pixels.
        rng = np.random.default_rng(5)
        random_bgr = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
        expected = cv2.cvtColor(random_bgr, cv2.COLOR_BGR2GRAY)
        luma = preprocessing.bgr_to_gray(random_bgr)
        self.assertEqual(luma.dtype, np.uint8)
        np.testing.assert_array_equal(luma, expected)

        # gamma < 1 brightens midtones; output stays clipped to uint8.
        flat = np.full((2, 2, 3), 64, np.uint8)
        linear = preprocessing.bgr_to_gray(flat, conv="equal")
        lifted = preprocessing.bgr_to_gray(flat, conv="equal", gamma=0.5)
        self.assertEqual(int(linear[0, 0]), 64)
        self.assertGreater(int(lifted[0, 0]), int(linear[0, 0]))
        self.assertLessEqual(int(preprocessing.bgr_to_gray(flat, gamma=0.01).max()), 255)


class TestFillNorm(unittest.TestCase):
    def test_ui_mask_fill_and_percentile_normalization(self):
        # UI pixels are replaced by the median of the background before the
        # percentile stretch, so the bright strip no longer skews the range.
        mm = np.full((10, 10), 200, np.uint8)
        mm[0, :] = 250
        ui_mask = np.zeros((10, 10), bool)
        ui_mask[0, :] = True
        mm_filled = mm.copy()
        mm_filled[ui_mask] = float(np.median(mm[1:, :]))

        expected = preprocessing.fill_norm(mm, ui_mask, (2, 98))
        direct = preprocessing.fill_norm(mm_filled, None, (2, 98))
        np.testing.assert_array_equal(expected, direct)
        unmasked = preprocessing.fill_norm(mm, None, (2, 98))
        self.assertNotEqual(int(expected[0, 0]), int(unmasked[0, 0]))

        # None and empty masks skip the fill step entirely.
        rng = np.random.default_rng(11)
        noise = rng.integers(0, 256, (12, 12), dtype=np.uint8)
        none_mask = preprocessing.fill_norm(noise, None, (2, 98))
        empty_mask = preprocessing.fill_norm(noise, np.zeros((0, 0), bool), (2, 98))
        np.testing.assert_array_equal(none_mask, empty_mask)
        self.assertEqual(none_mask.dtype, np.uint8)
        self.assertEqual(int(none_mask.min()), 0)
        self.assertEqual(int(none_mask.max()), 255)

        # shadow_fill_norm is fill_norm with the (2, 98) percentiles.
        mask = np.zeros((12, 12), bool)
        mask[:2, :] = True
        np.testing.assert_array_equal(
            preprocessing.shadow_fill_norm(noise, mask),
            preprocessing.fill_norm(noise, mask, (2, 98)),
        )


class TestCropWin(unittest.TestCase):
    def test_interior_and_reflected_edge_windows(self):
        mu = np.arange(100, dtype=np.uint8).reshape(10, 10)

        # Interior window: exact crop plus its top-left origin in map pixels.
        win, origin = preprocessing.crop_win(mu, cy=5.0, cx=4.0, rh=2, rw=3)
        self.assertEqual(origin, (3, 1))
        self.assertEqual(win.shape, (4, 6))
        np.testing.assert_array_equal(win, mu[3:7, 1:7])

        # Top and right edges are reflected (BORDER_REFLECT repeats the edge).
        edge, edge_origin = preprocessing.crop_win(mu, cy=0.4, cx=9.4, rh=3, rw=3)
        self.assertEqual(edge_origin, (-3, 6))
        self.assertEqual(edge.shape, (6, 6))
        self.assertEqual(int(edge[0, 0]), int(mu[2, 6]))
        self.assertEqual(int(edge[3, 3]), int(mu[0, 9]))
        self.assertEqual(int(edge[3, 4]), int(mu[0, 9]))
        self.assertEqual(int(edge[3, 5]), int(mu[0, 8]))

        # A window larger than the map reflects stepwise on both axes.
        tiny = np.full((3, 3), 9, np.uint8)
        tiny[1, 1] = 200
        big, big_origin = preprocessing.crop_win(tiny, cy=1.0, cx=1.0, rh=5, rw=5)
        self.assertEqual(big_origin, (-4, -4))
        self.assertEqual(big.shape, (10, 10))
        # The marker at map (1, 1) sits at window index 1 + 4 and is mirrored
        # across the borders (rows/cols 1, 5 and 8).
        self.assertEqual(int(big[5, 5]), 200)
        self.assertEqual(int((big == 200).sum()), 9)


if __name__ == "__main__":
    unittest.main()
