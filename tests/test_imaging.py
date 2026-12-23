"""Unit tests for the numpy/OpenCV -> PySide6 image conversion helpers."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from autopilot.ui.imaging import to_qimage, to_qpixmap  # noqa: E402

_QT_APP = QApplication.instance() or QApplication([])


class TestToQImage(unittest.TestCase):
    def test_converts_grayscale_bgr_and_bgra_arrays_and_rejects_invalid(self):
        # None, empty arrays and single-channel 3D arrays produce a null image.
        self.assertTrue(to_qimage(None).isNull())
        self.assertTrue(to_qimage(np.empty((0, 0), np.uint8)).isNull())
        self.assertTrue(to_qimage(np.zeros((4, 4, 0), np.uint8)).isNull())
        self.assertTrue(to_qimage(np.zeros((4, 4, 1), np.uint8)).isNull())

        # Grayscale -> Grayscale8.
        gray = np.array([[0, 128], [200, 255]], np.uint8)
        qgray = to_qimage(gray)
        self.assertFalse(qgray.isNull())
        self.assertEqual(qgray.format(), QImage.Format.Format_Grayscale8)
        self.assertEqual((qgray.width(), qgray.height()), (2, 2))
        self.assertEqual(qgray.pixelColor(0, 0).red(), 0)
        self.assertEqual(qgray.pixelColor(1, 0).red(), 128)
        self.assertEqual(qgray.pixelColor(0, 1).red(), 200)
        self.assertEqual(qgray.pixelColor(1, 1).red(), 255)

        # BGR (OpenCV order) -> BGR888 with the same colours preserved.
        bgr = np.array([[[10, 20, 30], [1, 2, 3]]], np.uint8)
        qbgr = to_qimage(bgr)
        self.assertFalse(qbgr.isNull())
        self.assertEqual(qbgr.format(), QImage.Format.Format_BGR888)
        self.assertEqual((qbgr.width(), qbgr.height()), (2, 1))
        c = qbgr.pixelColor(0, 0)
        self.assertEqual((c.red(), c.green(), c.blue()), (30, 20, 10))
        c2 = qbgr.pixelColor(1, 0)
        self.assertEqual((c2.red(), c2.green(), c2.blue()), (3, 2, 1))

        # BGRA -> ARGB32 with alpha preserved.
        bgra = np.array([[[10, 20, 30, 255]]], np.uint8)
        qbgra = to_qimage(bgra)
        self.assertFalse(qbgra.isNull())
        self.assertEqual(qbgra.format(), QImage.Format.Format_ARGB32)
        c3 = qbgra.pixelColor(0, 0)
        self.assertEqual((c3.red(), c3.green(), c3.blue(), c3.alpha()), (30, 20, 10, 255))

    def test_copies_contiguous_views_and_builds_qpixmaps(self):
        base = np.arange(36, dtype=np.uint8).reshape(6, 6)
        view = base[2:5]

        qimg = to_qimage(view)

        self.assertFalse(qimg.isNull())
        self.assertEqual((qimg.width(), qimg.height()), (6, 3))
        self.assertEqual(qimg.pixelColor(0, 0).red(), int(base[2, 0]))
        self.assertEqual(qimg.pixelColor(5, 2).red(), int(base[4, 5]))
        # The QImage owns its pixels: mutating the source must not change it.
        base[:] = 0
        self.assertNotEqual(qimg.pixelColor(0, 0).red(), 0)

        # to_qpixmap(): null for invalid input, converted pixels otherwise.
        self.assertTrue(to_qpixmap(None).isNull())
        self.assertTrue(to_qpixmap(np.empty((0, 0, 3), np.uint8)).isNull())

        img = np.zeros((3, 5, 3), np.uint8)
        img[:, :] = (10, 20, 30)  # BGR
        pix = to_qpixmap(img)
        self.assertFalse(pix.isNull())
        self.assertEqual((pix.width(), pix.height()), (5, 3))
        c = pix.toImage().pixelColor(2, 1)
        self.assertEqual((c.red(), c.green(), c.blue()), (30, 20, 10))


if __name__ == "__main__":
    unittest.main()
