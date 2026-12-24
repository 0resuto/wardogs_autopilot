"""Unit tests for the offline feature index.

Covers the tile helpers, the SIFT build/load round-trip on a tiny synthetic map
in a temporary directory, cache validation, radius/global queries and the CLI
entry point. No real map assets are touched.
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from autopilot.vision import featureindex, locator  # noqa: E402
from autopilot.vision.featureindex import FeatureIndex  # noqa: E402


def _texture(h: int = 80, w: int = 96, seed: int = 3) -> np.ndarray:
    """Small high-contrast blocky texture that SIFT finds plenty of keypoints in."""
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 60, (h, w), np.uint8)
    for _ in range(140):
        x = int(rng.integers(0, w - 12))
        y = int(rng.integers(0, h - 12))
        bw = int(rng.integers(4, 12))
        bh = int(rng.integers(4, 12))
        img[y : y + bh, x : x + bw] = int(rng.integers(140, 256))
    return img


class _Data(dict[str, Any]):
    """npz-like mapping with a `.files` list for FeatureIndex."""

    @property
    def files(self) -> list[str]:
        return list(self.keys())


def _index_data(
    pts_by_level: list[np.ndarray],
    desc_counts: list[int],
    tiles_by_level: list[np.ndarray],
    levels: tuple[float, ...] = (1.0, 0.8, 0.6),
    **extra: Any,
) -> _Data:
    data = _Data(
        ms=np.array(2.0),
        mu_h=np.array(1024),
        mu_w=np.array(1024),
        tile=np.array(512),
        levels=np.array(levels, np.float32),
    )
    for k, (pts, count, tiles) in enumerate(
        zip(pts_by_level, desc_counts, tiles_by_level, strict=True)
    ):
        desc = np.zeros((count, 4), np.float32)
        desc[:, 0] = np.arange(count, dtype=np.float32)
        data[f"pts_lv{k}"] = pts
        data[f"desc_lv{k}"] = desc
        data[f"tile_lv{k}"] = tiles
    data.update(extra)
    return data


class _FakeDetector:
    """Records the crops it is asked about and returns canned keypoints/descriptors."""

    def __init__(self, kp: list[Any], desc: np.ndarray | None) -> None:
        self.kp = kp
        self.desc = desc
        self.crops: list[np.ndarray] = []

    def detectAndCompute(self, crop: np.ndarray, _mask: Any) -> tuple[list[Any], np.ndarray | None]:
        self.crops.append(crop)
        return self.kp, self.desc


class TestTileHelpers(unittest.TestCase):
    def test_grid_padding_paths_detector_factory_and_tile_features(self):
        # _grid_dims rounds up and never returns zero.
        self.assertEqual(featureindex._grid_dims(1024, 512, 512), (2, 1))
        self.assertEqual(featureindex._grid_dims(513, 513, 512), (2, 2))
        self.assertEqual(featureindex._grid_dims(0, 0, 512), (1, 1))

        # _pad_to leaves large crops alone and reflects smaller ones stepwise.
        crop = np.arange(6, dtype=np.uint8).reshape(2, 3)
        self.assertIs(featureindex._pad_to(crop, 2, 3), crop)

        padded = featureindex._pad_to(crop, 5, 9)
        self.assertEqual(padded.shape, (5, 9))
        np.testing.assert_array_equal(padded[:2, :3], crop)
        # BORDER_REFLECT repeats the last row/column at the seam.
        np.testing.assert_array_equal(padded[2, :3], crop[1])
        np.testing.assert_array_equal(padded[:2, 3], crop[:, 2])

        # _feat_path keeps the legacy file name for SIFT only.
        with patch.object(featureindex, "_MAPS_DIR", os.path.join("root", "maps")):
            self.assertEqual(
                featureindex._feat_path("mini"), os.path.join("root", "maps", "mini_feat.npz")
            )
            self.assertEqual(
                featureindex._feat_path("mini", "sift"),
                os.path.join("root", "maps", "mini_feat.npz"),
            )
            self.assertEqual(
                featureindex._feat_path("mini", "orb"),
                os.path.join("root", "maps", "mini_feat_orb.npz"),
            )

        # _make_detector reuses the shared SIFT detector for the default contrast.
        self.assertIs(featureindex._make_detector(3000, 0.05), locator.SIFT)
        custom = featureindex._make_detector(3000, 0.08)
        self.assertIsNot(custom, locator.SIFT)
        self.assertAlmostEqual(custom.getContrastThreshold(), 0.08, places=5)

        # _tile_features() drops padded-border keypoints and sorts by response.
        kp = [
            SimpleNamespace(pt=(10.0, 10.0), response=1.0),
            SimpleNamespace(pt=(70.0, 10.0), response=9.0),  # outside the real tile
            SimpleNamespace(pt=(20.0, 15.0), response=3.0),
            SimpleNamespace(pt=(30.0, 20.0), response=2.0),
        ]
        desc = np.repeat(np.array([[0], [1], [2], [3]], np.uint8), 8, axis=1)
        detector = _FakeDetector(kp, desc)
        crop = np.full((64, 64), 100, np.uint8)

        feats = featureindex._tile_features(detector, crop, 64, 64, 10, None)

        assert feats is not None
        pts, kept = feats
        self.assertEqual(pts.dtype, np.float32)
        self.assertEqual(kept.dtype, np.uint8)
        # The padded-border keypoint is dropped and the rest sorted by response.
        self.assertEqual(pts.tolist(), [[20.0, 15.0], [30.0, 20.0], [10.0, 10.0]])
        self.assertEqual(kept[:, 0].tolist(), [2, 3, 0])

        capped = featureindex._tile_features(detector, crop, 64, 64, 2, None)
        assert capped is not None
        self.assertEqual(capped[0].tolist(), [[20.0, 15.0], [30.0, 20.0]])

        # norm_fn runs on the crop before detection.
        norm_detector = _FakeDetector(
            [SimpleNamespace(pt=(5.0, 5.0), response=1.0)], np.ones((1, 8), np.uint8)
        )
        small = np.full((32, 32), 10, np.uint8)
        assert (
            featureindex._tile_features(norm_detector, small, 32, 32, 10, lambda c: c + 50)
            is not None
        )
        self.assertEqual(int(norm_detector.crops[0][0, 0]), 60)

        # Empty descriptor sets and keypoints entirely in the padding return None.
        self.assertIsNone(
            featureindex._tile_features(_FakeDetector(kp, None), crop, 64, 64, 10, None)
        )
        empty = np.zeros((0, 8), np.uint8)
        self.assertIsNone(
            featureindex._tile_features(_FakeDetector(kp, empty), crop, 64, 64, 10, None)
        )
        self.assertIsNone(featureindex._tile_features(detector, small, 2, 2, 10, None))


class TestBuildAndLoad(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.mu = _texture()
        self.path = os.path.join(self.tmp.name, "mini_feat.npz")
        patches = [
            patch.object(featureindex, "_feat_path", return_value=self.path),
            patch.object(locator, "set_map"),
            patch.object(locator, "load_global_map", return_value=self.mu),
            patch.object(locator, "_mini_scale", return_value=2.0),
            patch.object(locator, "_gray_sig", return_value="desat-1.000|ms=2.0|src"),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_build_load_round_trip_tags_and_cache_validation(self):
        out = featureindex.build_index(
            "mini", levels=(1.0, 0.8), tile=64, max_per_tile=40, progress=True
        )
        self.assertEqual(out, self.path)
        self.assertTrue(os.path.exists(self.path))

        with np.load(self.path) as raw:
            self.assertEqual(str(raw["fmt"][0]), featureindex._INDEX_FMT)
            self.assertEqual(str(raw["kind"][0]), "sift")
            self.assertEqual(str(raw["norm"][0]), "raw")
            self.assertEqual(str(raw["gray_sig"][0]), "desat-1.000|ms=2.0|src")

        idx = featureindex.load_index("mini")
        assert idx is not None
        self.assertEqual(idx.name, "mini")
        self.assertEqual(idx.ms, 2.0)
        self.assertEqual((idx.mu_h, idx.mu_w), (80, 96))
        self.assertEqual(idx.tile, 64)
        self.assertEqual(idx.gray_sig, "desat-1.000|ms=2.0|src")
        self.assertEqual(idx.norm, "raw")
        self.assertEqual(idx.fmt, featureindex._INDEX_FMT)
        self.assertEqual(idx.kind, "sift")
        self.assertGreater(idx.total_features(), 0)
        self.assertEqual(sorted(round(float(lv["level"]), 2) for lv in idx._levels), [0.8, 1.0])
        for lv in idx._levels:
            self.assertEqual(lv["desc"].dtype, np.uint8)
            self.assertEqual(lv["desc"].shape[1], 128)
            self.assertEqual(len(lv["pts"]), len(lv["desc"]))
            self.assertEqual(len(lv["pts"]), len(lv["tile"]))
            self.assertTrue((lv["pts"][:, 0] >= 0).all())
            self.assertTrue((lv["pts"][:, 0] <= idx.mu_w).all())
            self.assertTrue((lv["pts"][:, 1] <= idx.mu_h).all())
            self.assertTrue(((lv["tile"] >= 0) & (lv["tile"] < lv["gw"] * lv["gh"])).all())
        self.assertEqual(idx.total_features(level=0), len(idx._levels[0]["desc"]))
        self.assertEqual(idx.total_features(), sum(len(lv["desc"]) for lv in idx._levels))
        self.assertIsInstance(idx.radius_candidates(48.0, 40.0, 200.0), list)
        self.assertEqual(len(idx.global_candidates()), 1)

        # A non-default detector contrast and normalization keep their tags.
        featureindex.build_index(
            "mini", levels=(1.0,), tile=64, max_per_tile=20, norm="perc298", contrast=0.04
        )
        rebuilt = featureindex.load_index("mini")
        assert rebuilt is not None
        self.assertEqual(rebuilt.norm, "perc298")

        # Unknown index kinds are rejected before the map is touched.
        other_path = os.path.join(self.tmp.name, "other_feat.npz")
        with (
            patch.object(featureindex, "_feat_path", return_value=other_path),
            self.assertRaises(ValueError),
        ):
            featureindex.build_index("mini", kind="orb")
        self.assertFalse(os.path.exists(other_path))

        # A missing or corrupt cache file loads as None instead of raising.
        os.remove(self.path)
        self.assertIsNone(featureindex.load_index("mini"))
        with open(self.path, "wb") as fh:
            fh.write(b"definitely not an npz file")
        self.assertIsNone(featureindex.load_index("mini"))

        # CLI: --build with explicit options when the cache is absent.
        os.remove(self.path)
        calls: list[dict[str, Any]] = []

        def fake_build(name: str, **kwargs: Any) -> str:
            calls.append({"name": name, **kwargs})
            return self.path

        argv = [
            "featureindex",
            "--build",
            "mini",
            "--levels",
            "0.6,1.0,0.8",
            "--max-per-tile",
            "12",
            "--contrast",
            "0.07",
            "--norm",
            "perc298",
            "--progress",
        ]
        with patch.object(sys, "argv", argv), patch.object(featureindex, "build_index", fake_build):
            featureindex.main()

        self.assertEqual(
            calls,
            [
                {
                    "name": "mini",
                    "levels": (1.0, 0.8, 0.6),
                    "max_per_tile": 12,
                    "contrast": 0.07,
                    "norm": "perc298",
                    "kind": "sift",
                    "progress": True,
                }
            ],
        )

        # An existing cache is kept unless --rebuild is passed.
        with open(self.path, "wb") as fh:
            fh.write(b"placeholder")
        calls.clear()
        with (
            patch.object(sys, "argv", ["featureindex", "--build", "mini"]),
            patch.object(featureindex, "build_index", fake_build),
        ):
            featureindex.main()
        self.assertEqual(calls, [])

        with (
            patch.object(sys, "argv", ["featureindex", "--build", "mini", "--rebuild"]),
            patch.object(featureindex, "build_index", fake_build),
        ):
            featureindex.main()
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["kind"], "sift")
        self.assertEqual(calls[0]["norm"], "raw")
        self.assertEqual(calls[0]["max_per_tile"], featureindex.MAX_PER_TILE)
        self.assertEqual(calls[0]["contrast"], 0.05)
        self.assertEqual(calls[0]["levels"], featureindex.LEVELS)

        # A failed build is logged, not raised.
        with (
            patch.object(sys, "argv", ["featureindex", "--build", "mini", "--rebuild"]),
            patch.object(featureindex, "build_index", return_value=None),
            self.assertLogs("featureindex", level="ERROR") as logs,
        ):
            featureindex.main()
        self.assertTrue(any("build failed" in line for line in logs.output))

        # Running without --build is an argparse usage error.
        stderr = io.StringIO()
        with (
            patch.object(sys, "argv", ["featureindex"]),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit),
        ):
            featureindex.main()
        self.assertIn("--build", stderr.getvalue())


class TestFeatureIndexQueries(unittest.TestCase):
    def _index(self, **extra: Any) -> FeatureIndex:
        pts = [
            np.array([[10.0, 10.0], [20.0, 20.0], [600.0, 10.0]], np.float32),
            np.array([[5.0, 5.0], [400.0, 400.0]], np.float32),
            np.array([[5.0, 5.0]], np.float32),
        ]
        tiles = [np.array([0, 0, 1], np.int32), np.array([0, 3], np.int32), np.array([0], np.int32)]
        return FeatureIndex("t", _index_data(pts, [3, 2, 1], tiles, **extra))

    def test_levels_metadata_radius_and_global_queries(self):
        idx = self._index()

        # Levels are sorted by descending descriptor count; missing tags default.
        self.assertEqual([round(float(lv["level"]), 2) for lv in idx._levels], [1.0, 0.8, 0.6])
        self.assertIsNone(idx.gray_sig)
        self.assertIsNone(idx.norm)
        self.assertIsNone(idx.fmt)
        self.assertEqual(idx.kind, "sift")
        self.assertEqual(idx.total_features(), 6)
        self.assertEqual(idx.total_features(level=1), 2)
        for lv in idx._levels:
            self.assertEqual(lv["desc"].dtype, np.uint8)

        # Present metadata tags are read; empty tag arrays are ignored.
        tagged = self._index(
            gray_sig=np.array(["desat-1.000|ms=2.0"]),
            norm=np.array(["raw"]),
            fmt=np.array(["u8z"]),
            kind=np.array(["sift"]),
        )
        self.assertEqual(tagged.gray_sig, "desat-1.000|ms=2.0")
        self.assertEqual(tagged.norm, "raw")
        self.assertEqual(tagged.fmt, "u8z")
        self.assertEqual(tagged.kind, "sift")
        empty = self._index(gray_sig=np.array([], dtype="U8"), kind=np.array([], dtype="U8"))
        self.assertIsNone(empty.gray_sig)
        self.assertEqual(empty.kind, "sift")

        # Radius query: distance-filtered points from every overlapping level,
        # sorted by point count, and filterable to a single level.
        found = idx.radius_candidates(15.0, 15.0, 20.0)
        self.assertEqual(len(found), 3)
        self.assertEqual(len(found[0][1]), 2)  # level 0 has the most points in range
        self.assertTrue(all(pts.shape[0] > 0 for _lvl, pts, _desc in found))

        only_mid = idx.radius_candidates(15.0, 15.0, 20.0, level=1)
        self.assertEqual(len(only_mid), 1)
        lvl, pts, desc = only_mid[0]
        self.assertEqual(lvl, 1)
        np.testing.assert_array_equal(pts, [[5.0, 5.0]])
        self.assertEqual(desc.shape, (1, 4))

        # Circles outside the map or over an empty tile yield no candidates.
        self.assertEqual(idx.radius_candidates(-1000.0, -1000.0, 10.0), [])
        self.assertEqual(idx.radius_candidates(1000.0, 1000.0, 5.0), [])

        # Global candidates return the densest level, uniformly subsampled to cap.
        full = idx.global_candidates()
        self.assertEqual(len(full), 1)
        lvl, pts, desc = full[0]
        self.assertEqual(lvl, 0)
        self.assertEqual((len(pts), len(desc)), (3, 3))

        capped = idx.global_candidates(cap=2)
        _lvl, pts2, desc2 = capped[0]
        self.assertEqual(len(pts2), 2)
        np.testing.assert_array_equal(pts2, [[10.0, 10.0], [600.0, 10.0]])
        self.assertEqual(len(desc2), 2)


if __name__ == "__main__":
    unittest.main()
