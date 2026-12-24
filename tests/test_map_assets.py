"""Unit tests for the map asset catalog tools (build + download)."""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from typing import Any
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _load_tool(name: str):
    path = os.path.join(ROOT, "tools", f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_png_header(path: str, width: int, height: int) -> None:
    """Write a minimal 24-byte PNG header (signature + IHDR size) for header tests."""
    head = (
        b"\x89PNG\r\n\x1a\n"
        + (13).to_bytes(4, "big")
        + b"IHDR"
        + width.to_bytes(4, "big")
        + height.to_bytes(4, "big")
    )
    with open(path, "wb") as f:
        f.write(head)


def _write_map_artifacts(tool: Any, maps_dir: str, name: str, size: int) -> None:
    """Create the gray signature and every artifact refresh_entry expects for `name`."""
    for suffix in tool.artifact_suffixes({"size": [size, size]}):
        with open(os.path.join(maps_dir, f"{name}{suffix}"), "wb") as f:
            f.write(f"payload-{suffix}".encode())
    with open(os.path.join(maps_dir, f"{name}_gray.txt"), "w", encoding="utf-8") as f:
        f.write("desat-1.000|ms=2.6544|123-456")


class TestBuildMapAssets(unittest.TestCase):
    def test_refresh_entry_records_artifacts_and_source(self):
        tool = _load_tool("build_map_assets")
        with tempfile.TemporaryDirectory() as tmp:
            tool.DATA_MAPS = tmp
            suffixes = tool.artifact_suffixes({"size": [32768, 32768]})
            for suffix in suffixes:
                with open(os.path.join(tmp, f"zestafona{suffix}"), "wb") as f:
                    f.write(f"payload-{suffix}".encode())
            with open(os.path.join(tmp, "zestafona_gray.txt"), "w", encoding="utf-8") as f:
                f.write("desat-1.000|ms=2.6544|123-456")

            catalog: dict[str, Any] = {"maps": {"zestafona": {"files": {"zestafona_map.png": {}}}}}

            count, total = tool.refresh_entry(catalog, "zestafona")

            entry = catalog["maps"]["zestafona"]
            self.assertEqual(count, len(suffixes))
            self.assertGreater(total, 0)
            self.assertNotIn("files", entry)
            self.assertEqual(entry["source"], "123-456")
            meta = entry["artifacts"]["zestafona_mu.npy"]
            payload = b"payload-_mu.npy"
            self.assertEqual(meta["size"], len(payload))
            self.assertEqual(meta["sha256"], hashlib.sha256(payload).hexdigest())

    def test_refresh_entry_rejects_missing_artifact(self):
        tool = _load_tool("build_map_assets")
        with tempfile.TemporaryDirectory() as tmp:
            tool.DATA_MAPS = tmp
            with open(os.path.join(tmp, "zestafona_gray.txt"), "w", encoding="utf-8") as f:
                f.write("desat-1.000|ms=2.6544|123-456")
            catalog: dict[str, Any] = {"maps": {"zestafona": {}}}

            with self.assertRaises(SystemExit):
                tool.refresh_entry(catalog, "zestafona")


class TestArchiveDistribution(unittest.TestCase):
    def test_export_builds_a_zip_with_exactly_the_artifacts(self):
        tool = _load_tool("build_map_assets")
        with tempfile.TemporaryDirectory() as tmp:
            maps_dir = os.path.join(tmp, "maps")
            out_dir = os.path.join(tmp, "out")
            os.makedirs(maps_dir)
            tool.DATA_MAPS = maps_dir
            suffixes = tool.artifact_suffixes({"size": [32768, 32768]})
            for suffix in suffixes:
                with open(os.path.join(maps_dir, f"zestafona{suffix}"), "wb") as f:
                    f.write(f"payload-{suffix}".encode())

            meta = tool.export_artifacts("zestafona", {"size": [32768, 32768]}, out_dir)

            zip_path = os.path.join(out_dir, "zestafona.zip")
            self.assertTrue(os.path.exists(zip_path))
            self.assertEqual(meta["name"], "zestafona.zip")
            self.assertEqual(meta["size"], os.path.getsize(zip_path))
            self.assertEqual(
                meta["sha256"], hashlib.sha256(open(zip_path, "rb").read()).hexdigest()
            )
            with zipfile.ZipFile(zip_path) as zf:
                self.assertEqual(sorted(zf.namelist()), sorted(f"zestafona{s}" for s in suffixes))

    def test_extract_archive_verifies_and_places_files(self):
        from autopilot.vision import asset_sync

        with tempfile.TemporaryDirectory() as tmp:
            payload = b"map-artifact"
            zip_path = os.path.join(tmp, "mini.zip")
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("mini_mu.npy", payload)
            info = {
                "artifacts": {
                    "mini_mu.npy": {
                        "size": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                }
            }

            self.assertTrue(asset_sync.extract_archive("mini", info, zip_path, tmp))

            self.assertTrue(os.path.exists(os.path.join(tmp, "mini_mu.npy")))
            self.assertFalse(os.path.exists(os.path.join(tmp, ".extract_mini")))

    def test_extract_archive_rejects_corruption_and_unsafe_names(self):
        from autopilot.vision import asset_sync

        with tempfile.TemporaryDirectory() as tmp:
            zip_path = os.path.join(tmp, "mini.zip")
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("mini_mu.npy", b"corrupted")
                zf.writestr("evil.txt", b"x")

            info = {
                "artifacts": {
                    "mini_mu.npy": {
                        "size": 9,
                        "sha256": hashlib.sha256(b"expected").hexdigest(),
                    }
                }
            }
            self.assertFalse(asset_sync.extract_archive("mini", info, zip_path, tmp))
            self.assertFalse(os.path.exists(os.path.join(tmp, "mini_mu.npy")))

            unsafe = {
                "artifacts": {
                    "../evil.txt": {"size": 1, "sha256": hashlib.sha256(b"x").hexdigest()}
                }
            }
            self.assertFalse(asset_sync.extract_archive("mini", unsafe, zip_path, tmp))


class TestDownloadMapCatalog(unittest.TestCase):
    def test_repo_catalog_describes_derived_artifacts_only(self):
        from autopilot.vision import asset_sync

        catalog = asset_sync.load_catalog(os.path.join(ROOT, "data", "maps"))

        self.assertNotEqual(catalog.get("repo"), "owner/wardogs-autopilot")
        for name, info in catalog["maps"].items():
            self.assertNotIn("files", info)
            self.assertTrue(info.get("source"), name)
            artifacts = info.get("artifacts")
            self.assertTrue(artifacts, name)
            for fname, meta in artifacts.items():
                self.assertTrue(fname.startswith(name), fname)
                self.assertGreater(meta["size"], 0, fname)
                self.assertEqual(len(meta["sha256"]), 64, fname)
            archive = info.get("archive")
            self.assertTrue(archive, name)
            self.assertEqual(archive["name"], f"{name}.zip", name)
            self.assertGreater(archive["size"], 0, name)
            self.assertEqual(len(archive["sha256"]), 64, name)

    def test_verify_map_accepts_matching_and_rejects_corrupt(self):
        from autopilot.vision import asset_sync

        with tempfile.TemporaryDirectory() as tmp:
            data = b"artifact"
            path = os.path.join(tmp, "bakurani_mu.npy")
            with open(path, "wb") as f:
                f.write(data)
            catalog = {
                "maps": {
                    "bakurani": {
                        "artifacts": {
                            "bakurani_mu.npy": {
                                "size": len(data),
                                "sha256": hashlib.sha256(data).hexdigest(),
                            }
                        }
                    }
                }
            }

            self.assertTrue(asset_sync.verify_map("bakurani", catalog, tmp))

            with open(path, "wb") as f:
                f.write(b"corrupted")

            self.assertFalse(asset_sync.verify_map("bakurani", catalog, tmp))


class TestCustomMapHelpers(unittest.TestCase):
    def test_read_png_size_parses_header(self):
        tool = _load_tool("build_map_assets")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "map_map.png")
            _write_png_header(path, 32768, 32768)
            self.assertEqual(tool.read_png_size(path), (32768, 32768))
            _write_png_header(path, 16384, 8192)
            self.assertEqual(tool.read_png_size(path), (16384, 8192))

    def test_read_png_size_accepts_real_png(self):
        import cv2
        import numpy as np

        tool = _load_tool("build_map_assets")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "map_map.png")
            self.assertTrue(cv2.imwrite(path, np.zeros((30, 40, 3), dtype=np.uint8)))
            self.assertEqual(tool.read_png_size(path), (40, 30))

    def test_read_png_size_rejects_bad_files(self):
        tool = _load_tool("build_map_assets")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                tool.read_png_size(os.path.join(tmp, "missing_map.png"))

            not_png = os.path.join(tmp, "not_png.png")
            with open(not_png, "wb") as f:
                f.write(b"GIF89a" + b"\x00" * 32)
            with self.assertRaises(ValueError):
                tool.read_png_size(not_png)

            truncated = os.path.join(tmp, "truncated.png")
            with open(truncated, "wb") as f:
                f.write(b"\x89PNG\r\n\x1a\n\x00\x00")
            with self.assertRaises(ValueError):
                tool.read_png_size(truncated)

            zero = os.path.join(tmp, "zero_map.png")
            _write_png_header(zero, 0, 0)
            with self.assertRaises(ValueError):
                tool.read_png_size(zero)

    def test_compute_m_per_px_uses_game_span_or_override(self):
        tool = _load_tool("build_map_assets")
        self.assertEqual(tool.compute_m_per_px(32768), 0.498046875)
        self.assertEqual(tool.compute_m_per_px(16384), 0.99609375)
        self.assertEqual(tool.compute_m_per_px(16384, 0.5), 0.5)
        for bad in (0.0, -0.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                tool.compute_m_per_px(16384, bad)

    def test_validate_map_name(self):
        tool = _load_tool("build_map_assets")
        self.assertEqual(tool.validate_map_name("my_map"), "my_map")
        for bad in ("", "   ", "a/b", "a\\b", "..", ".", " leading"):
            with self.assertRaises(ValueError):
                tool.validate_map_name(bad)

    def test_add_map_entry_registers_default_fields(self):
        tool = _load_tool("build_map_assets")
        with tempfile.TemporaryDirectory() as tmp:
            tool.DATA_MAPS = tmp
            _write_png_header(os.path.join(tmp, "my_custom_map_map.png"), 16384, 16384)
            catalog: dict[str, Any] = {"maps": {"zestafona": {"display_name": "Zestafona"}}}

            entry = tool.add_map_entry(catalog, "my_custom_map")

            self.assertEqual(
                entry,
                {
                    "display_name": "My Custom Map",
                    "size": [16384, 16384],
                    "m_per_px": 0.99609375,
                    "mini_scale": 2.6544,
                },
            )
            self.assertEqual(catalog["maps"]["my_custom_map"], entry)
            self.assertEqual(catalog["maps"]["zestafona"], {"display_name": "Zestafona"})
            self.assertNotIn("archive", entry)

    def test_add_map_entry_32768_and_overrides(self):
        tool = _load_tool("build_map_assets")
        with tempfile.TemporaryDirectory() as tmp:
            _write_png_header(os.path.join(tmp, "big_map.png"), 32768, 32768)
            catalog: dict[str, Any] = {"maps": {}}
            entry = tool.add_map_entry(catalog, "big", tmp, display_name=" Big Range ")
            self.assertEqual(entry["display_name"], "Big Range")
            self.assertEqual(entry["size"], [32768, 32768])
            self.assertEqual(entry["m_per_px"], 0.498046875)
            self.assertEqual(entry["mini_scale"], 2.6544)

            _write_png_header(os.path.join(tmp, "scaled_map.png"), 16384, 16384)
            entry = tool.add_map_entry(catalog, "scaled", tmp, m_per_px=1.25)
            self.assertEqual(entry["m_per_px"], 1.25)

    def test_add_map_entry_rejects_bad_input(self):
        tool = _load_tool("build_map_assets")
        with tempfile.TemporaryDirectory() as tmp:
            _write_png_header(os.path.join(tmp, "wide_map.png"), 16384, 8192)
            _write_png_header(os.path.join(tmp, "square_map.png"), 16384, 16384)
            _write_png_header(os.path.join(tmp, "small_map.png"), 512, 512)
            _write_png_header(os.path.join(tmp, "odd_map.png"), 3000, 3000)
            _write_png_header(os.path.join(tmp, "huge_map.png"), 65536, 65536)
            catalog: dict[str, Any] = {"maps": {}}
            with self.assertRaises(ValueError):
                tool.add_map_entry(catalog, "wide", tmp)
            for bad_size in ("small", "odd", "huge"):
                with self.assertRaises(ValueError) as ctx:
                    tool.add_map_entry(catalog, bad_size, tmp)
                self.assertIn("power of two", str(ctx.exception))
            with self.assertRaises(ValueError):
                tool.add_map_entry(catalog, "bad/name", tmp)
            with self.assertRaises(ValueError):
                tool.add_map_entry(catalog, "", tmp)
            with self.assertRaises(ValueError):
                tool.add_map_entry(catalog, "missing", tmp)
            with self.assertRaises(ValueError):
                tool.add_map_entry(catalog, "square", tmp, m_per_px=0.0)
            with self.assertRaises(ValueError):
                tool.add_map_entry(catalog, "square", tmp, display_name="   ")
            self.assertEqual(catalog["maps"], {})

    def test_add_map_entry_rejects_duplicate(self):
        tool = _load_tool("build_map_assets")
        with tempfile.TemporaryDirectory() as tmp:
            _write_png_header(os.path.join(tmp, "zestafona_map.png"), 16384, 16384)
            original = {"display_name": "Zestafona", "size": [32768, 32768]}
            catalog: dict[str, Any] = {"maps": {"zestafona": dict(original)}}

            with self.assertRaises(ValueError) as ctx:
                tool.add_map_entry(catalog, "zestafona", tmp, display_name="Other")

            self.assertIn("already in the catalog", str(ctx.exception))
            self.assertEqual(catalog["maps"]["zestafona"], original)


class TestCustomMapCLI(unittest.TestCase):
    def _setup_dir(self, tool: Any, tmp: str, maps: dict[str, Any] | None = None) -> str:
        tool.DATA_MAPS = tmp
        catalog_path = os.path.join(tmp, "catalog.json")
        with open(catalog_path, "w", encoding="utf-8") as f:
            json.dump({"repo": "owner/example", "notes": ["old"], "maps": maps or {}}, f)
        tool.CATALOG_PATH = catalog_path
        return catalog_path

    def _run_main(self, tool: Any, argv: list[str]) -> tuple[str, str]:
        out = io.StringIO()
        err = io.StringIO()
        with (
            patch.object(sys, "argv", ["build_map_assets.py", *argv]),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            tool.main()
        return out.getvalue(), err.getvalue()

    def _run_main_error(self, tool: Any, argv: list[str]) -> str:
        out = io.StringIO()
        err = io.StringIO()
        with (
            patch.object(sys, "argv", ["build_map_assets.py", *argv]),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
            self.assertRaises(SystemExit) as ctx,
        ):
            tool.main()
        self.assertEqual(ctx.exception.code, 1)
        return err.getvalue()

    def test_add_rebuilds_caches_and_registers_entry(self):
        tool = _load_tool("build_map_assets")
        with tempfile.TemporaryDirectory() as tmp:
            existing = {
                "display_name": "Zestafona",
                "size": [32768, 32768],
                "m_per_px": 0.498046875,
                "mini_scale": 2.6544,
                "source": "1-2",
                "artifacts": {"zestafona_mu.npy": {"size": 1, "sha256": "x"}},
            }
            catalog_path = self._setup_dir(tool, tmp, {"zestafona": dict(existing)})
            _write_png_header(os.path.join(tmp, "my_map_map.png"), 16384, 16384)
            calls: list[str] = []

            def fake_rebuild(name: str) -> None:
                calls.append(name)
                _write_map_artifacts(tool, tmp, name, 16384)

            with patch.object(tool, "rebuild_caches", side_effect=fake_rebuild):
                out, err = self._run_main(tool, ["my_map", "--add"])

            self.assertEqual(calls, ["my_map"])
            self.assertEqual(err, "")
            self.assertIn("m_per_px=0.99609375", out)
            with open(catalog_path, encoding="utf-8") as f:
                catalog = json.load(f)
            entry = catalog["maps"]["my_map"]
            self.assertEqual(entry["display_name"], "My Map")
            self.assertEqual(entry["size"], [16384, 16384])
            self.assertEqual(entry["m_per_px"], 0.99609375)
            self.assertEqual(entry["mini_scale"], 2.6544)
            self.assertEqual(entry["source"], "123-456")
            self.assertNotIn("archive", entry)
            expected_artifacts = tool.artifact_suffixes({"size": [16384, 16384]})
            self.assertEqual(
                sorted(entry["artifacts"]), sorted(f"my_map{s}" for s in expected_artifacts)
            )
            self.assertNotIn("my_map_map.png", entry["artifacts"])
            self.assertEqual(catalog["maps"]["zestafona"], existing)
            self.assertEqual(catalog["notes"], tool.CATALOG_NOTES)

    def test_add_overrides_and_exports_derived_archive(self):
        tool = _load_tool("build_map_assets")
        with tempfile.TemporaryDirectory() as tmp:
            catalog_path = self._setup_dir(tool, tmp)
            _write_png_header(os.path.join(tmp, "range_map.png"), 32768, 32768)
            out_dir = os.path.join(tmp, "dist")

            def fake_rebuild(name: str) -> None:
                _write_map_artifacts(tool, tmp, name, 32768)

            with patch.object(tool, "rebuild_caches", side_effect=fake_rebuild):
                self._run_main(
                    tool,
                    [
                        "range",
                        "--add",
                        "--display-name",
                        "Big Range",
                        "--m-per-px",
                        "0.5",
                        "--export",
                        out_dir,
                    ],
                )

            with open(catalog_path, encoding="utf-8") as f:
                entry = json.load(f)["maps"]["range"]
            self.assertEqual(entry["display_name"], "Big Range")
            self.assertEqual(entry["size"], [32768, 32768])
            self.assertEqual(entry["m_per_px"], 0.5)
            self.assertEqual(entry["archive"]["name"], "range.zip")
            zip_path = os.path.join(out_dir, "range.zip")
            with open(zip_path, "rb") as zf_raw:
                self.assertEqual(
                    entry["archive"]["sha256"], hashlib.sha256(zf_raw.read()).hexdigest()
                )
            with zipfile.ZipFile(zip_path) as zf:
                names = sorted(zf.namelist())
            self.assertEqual(names, sorted(f"range{s}" for s in tool.artifact_suffixes(entry)))
            self.assertNotIn("range_map.png", names)

    def test_add_rejects_bad_arguments_and_inputs(self):
        tool = _load_tool("build_map_assets")
        with tempfile.TemporaryDirectory() as tmp:
            catalog_path = self._setup_dir(tool, tmp, {"zestafona": {"display_name": "Zestafona"}})
            _write_png_header(os.path.join(tmp, "zestafona_map.png"), 16384, 16384)
            _write_png_header(os.path.join(tmp, "wide_map.png"), 16384, 8192)
            _write_png_header(os.path.join(tmp, "zero_map.png"), 0, 0)
            _write_png_header(os.path.join(tmp, "odd_map.png"), 3000, 3000)
            _write_png_header(os.path.join(tmp, "fresh_map.png"), 16384, 16384)
            with open(catalog_path, "rb") as f:
                before = f.read()

            cases = [
                (["--all", "--add"], "--all"),
                (["--add"], "map name"),
                (["one", "two", "--add"], "map name"),
                (["zestafona", "--m-per-px", "0.5"], "--add"),
                (["zestafona", "--display-name", "X"], "--add"),
                (["zestafona", "--add"], "already in the catalog"),
                (["missing", "--add"], "not found"),
                (["wide", "--add"], "square"),
                (["zero", "--add"], "zero size"),
                (["odd", "--add"], "power of two"),
                (["sub/name", "--add"], "path separators"),
                (["", "--add"], "empty"),
                (["fresh", "--add", "--m-per-px", "0"], "positive"),
                (["fresh", "--add", "--display-name", "  "], "display-name"),
            ]
            with patch.object(tool, "rebuild_caches") as rebuild:
                for argv, expected in cases:
                    with self.subTest(argv=argv):
                        err = self._run_main_error(tool, argv)
                        self.assertIn(expected, err)
                        rebuild.assert_not_called()
                        with open(catalog_path, "rb") as f:
                            self.assertEqual(f.read(), before)

    def test_add_reports_rebuild_failure_without_writing_catalog(self):
        tool = _load_tool("build_map_assets")
        with tempfile.TemporaryDirectory() as tmp:
            catalog_path = self._setup_dir(tool, tmp)
            _write_png_header(os.path.join(tmp, "broken_map.png"), 16384, 16384)
            with open(catalog_path, "rb") as f:
                before = f.read()

            with patch.object(tool, "rebuild_caches", side_effect=OSError("bad image data")):
                err = self._run_main_error(tool, ["broken", "--add"])

            self.assertIn("bad image data", err)
            with open(catalog_path, "rb") as f:
                self.assertEqual(f.read(), before)

    def test_existing_refresh_and_rebuild_still_work(self):
        tool = _load_tool("build_map_assets")
        with tempfile.TemporaryDirectory() as tmp:
            catalog = {
                "zestafona": {
                    "display_name": "Zestafona",
                    "size": [32768, 32768],
                    "m_per_px": 0.498046875,
                    "mini_scale": 2.6544,
                }
            }
            catalog_path = self._setup_dir(tool, tmp, catalog)
            _write_map_artifacts(tool, tmp, "zestafona", 32768)

            with patch.object(tool, "rebuild_caches") as rebuild:
                out, err = self._run_main(tool, ["zestafona"])
            rebuild.assert_not_called()
            self.assertEqual(err, "")
            self.assertIn("zestafona_mu.npy", out)
            with open(catalog_path, encoding="utf-8") as f:
                entry = json.load(f)["maps"]["zestafona"]
            self.assertEqual(entry["source"], "123-456")
            self.assertIn("zestafona_mu.npy", entry["artifacts"])

            with patch.object(tool, "rebuild_caches") as rebuild:
                self._run_main(tool, ["zestafona", "--rebuild"])
            rebuild.assert_called_once_with("zestafona")

            err = self._run_main_error(tool, ["nonexistent"])
            self.assertIn("not in the catalog", err)


if __name__ == "__main__":
    unittest.main()
