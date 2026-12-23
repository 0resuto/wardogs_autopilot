"""Unit tests for the map asset sync pipeline (catalog, download, extract, verify).

Network access is mocked: downloads stream from an in-memory response object and
archives are tiny zips created in a temporary directory.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
import zipfile
from typing import Any
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from autopilot.vision import asset_sync  # noqa: E402


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _FakeResponse:
    """Minimal urlopen() context manager: headers plus chunked read()."""

    def __init__(self, chunks: list[bytes], content_length: str | None = None) -> None:
        self._chunks = list(chunks)
        self.headers = {"Content-Length": content_length} if content_length is not None else {}
        self.closed = False

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.closed = True

    def read(self, _size: int = -1) -> bytes:
        return self._chunks.pop(0) if self._chunks else b""


class _FailingResponse(_FakeResponse):
    """Response that fails mid-stream after delivering its first chunk."""

    def read(self, _size: int = -1) -> bytes:
        if self._chunks:
            return self._chunks.pop(0)
        raise OSError("connection reset")


def _make_zip(path: str, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for name, payload in members.items():
            zf.writestr(name, payload)


def _archive_catalog(name: str = "mini", members: dict[str, bytes] | None = None) -> dict[str, Any]:
    """Catalog entry for one map whose archive holds `members` (default: one mu file)."""
    if members is None:
        members = {f"{name}_mu.npy": b"map-artifact-bytes"}
    handle = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    handle.close()
    try:
        _make_zip(handle.name, members)
        with open(handle.name, "rb") as fh:
            zip_bytes = fh.read()
    finally:
        os.remove(handle.name)
    return {
        "maps": {
            name: {
                "artifacts": {
                    filename: {"size": len(payload), "sha256": _sha(payload)}
                    for filename, payload in members.items()
                },
                "archive": {
                    "name": f"{name}.zip",
                    "size": len(zip_bytes),
                    "sha256": _sha(zip_bytes),
                },
            }
        }
    }


class TestCatalogAndHelpers(unittest.TestCase):
    def test_catalog_loading_env_overrides_byte_format_and_sha256(self):
        # load_catalog(): absent, malformed, non-dict and valid catalog files.
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(asset_sync.load_catalog(tmp), {})

            with open(os.path.join(tmp, "catalog.json"), "w", encoding="utf-8") as fh:
                fh.write("{not json")
            self.assertEqual(asset_sync.load_catalog(tmp), {})

            with open(os.path.join(tmp, "catalog.json"), "w", encoding="utf-8") as fh:
                json.dump(["not", "a", "dict"], fh)
            self.assertEqual(asset_sync.load_catalog(tmp), {})

            catalog = {"repo": "owner/repo", "tag": "v1", "maps": {"mini": {}}}
            with open(os.path.join(tmp, "catalog.json"), "w", encoding="utf-8") as fh:
                json.dump(catalog, fh)
            self.assertEqual(asset_sync.load_catalog(tmp), catalog)

        # resolve_repo_tag(): catalog values, empty catalog, env overrides.
        catalog_tags = {"repo": "owner/repo", "tag": "maps_v1"}
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("WARDOGS_ASSET_REPO", None)
            os.environ.pop("WARDOGS_ASSET_TAG", None)
            self.assertEqual(asset_sync.resolve_repo_tag(catalog_tags), ("owner/repo", "maps_v1"))
            self.assertEqual(asset_sync.resolve_repo_tag({}), ("", ""))
        with patch.dict(os.environ, {"WARDOGS_ASSET_REPO": "fork/repo", "WARDOGS_ASSET_TAG": "v9"}):
            self.assertEqual(asset_sync.resolve_repo_tag(catalog_tags), ("fork/repo", "v9"))

        # format_bytes(): binary units up to TB.
        self.assertEqual(asset_sync.format_bytes(0).strip(), "0.0 B")
        self.assertEqual(asset_sync.format_bytes(512).strip(), "512.0 B")
        self.assertEqual(asset_sync.format_bytes(1536).strip(), "1.5 KB")
        self.assertEqual(asset_sync.format_bytes(5 * 1024**2).strip(), "5.0 MB")
        self.assertEqual(asset_sync.format_bytes(1.25 * 1024**3).strip(), "1.2 GB")
        self.assertEqual(asset_sync.format_bytes(2 * 1024**4).strip(), "2.0 TB")

        # sha256_file(): hashes across read chunks.
        payload = b"x" * (1024 * 1024 + 17)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "big.bin")
            with open(path, "wb") as fh:
                fh.write(payload)
            self.assertEqual(asset_sync.sha256_file(path), _sha(payload))


class TestDownloadFile(unittest.TestCase):
    def test_streams_chunks_verifies_sha_reports_progress_and_cleans_up_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, "nested", "file.bin")

            # Chunked streaming with Content-Length, progress and case-insensitive sha.
            payload = b"A" * 4096
            response = _FakeResponse(
                [payload[:1024], payload[1024:2048], payload[2048:]],
                content_length=str(len(payload)),
            )
            progress: list[str] = []
            with patch.object(
                asset_sync.urllib.request, "urlopen", return_value=response
            ) as urlopen:
                ok = asset_sync.download_file(
                    "https://example.test/file.bin",
                    dest,
                    None,
                    _sha(payload).upper(),
                    progress.append,
                )
            self.assertTrue(ok)
            request = urlopen.call_args.args[0]
            self.assertEqual(request.full_url, "https://example.test/file.bin")
            self.assertEqual(request.get_header("User-agent"), "wardogs-autopilot-downloader")
            with open(dest, "rb") as fh:
                self.assertEqual(fh.read(), payload)
            self.assertFalse(os.path.exists(dest + ".tmp"))
            self.assertTrue(response.closed)
            self.assertEqual(len(progress), 2)
            self.assertTrue(progress[0].startswith("Downloading 1.0 KB / 4.0 KB (25%, "))
            self.assertTrue(progress[-1].startswith("Downloading 4.0 KB / 4.0 KB (100%, "))
            self.assertTrue(progress[-1].endswith("/s)"))

            # No Content-Length and no expected size: progress has no total.
            progress.clear()
            with patch.object(
                asset_sync.urllib.request, "urlopen", return_value=_FakeResponse([b"0123456789"])
            ):
                ok = asset_sync.download_file(
                    "https://example.test/blob", dest, None, None, progress.append
                )
            self.assertTrue(ok)
            self.assertEqual(progress, ["Downloading 10.0 B"])

            # expected_size is the fallback total when headers lack Content-Length.
            progress.clear()
            with patch.object(
                asset_sync.urllib.request, "urlopen", return_value=_FakeResponse([b"abc"])
            ):
                ok = asset_sync.download_file(
                    "https://example.test/blob", dest, 3, _sha(b"abc"), progress.append
                )
            self.assertTrue(ok)
            self.assertIn("/ 3.0 B", progress[-1])

            # Checksum mismatch: no destination, no temp file, stderr notice.
            os.remove(dest)
            stderr = io.StringIO()
            with (
                patch.object(
                    asset_sync.urllib.request,
                    "urlopen",
                    return_value=_FakeResponse([b"tampered"], content_length="8"),
                ),
                contextlib.redirect_stderr(stderr),
            ):
                ok = asset_sync.download_file(
                    "https://example.test/blob", dest, 8, _sha(b"expected")
                )
            self.assertFalse(ok)
            self.assertFalse(os.path.exists(dest))
            self.assertFalse(os.path.exists(dest + ".tmp"))
            self.assertIn("Checksum mismatch", stderr.getvalue())

            # URLError before any bytes arrive.
            with patch.object(
                asset_sync.urllib.request,
                "urlopen",
                side_effect=urllib.error.URLError("offline"),
            ):
                ok = asset_sync.download_file("https://example.test/blob", dest, None, None)
            self.assertFalse(ok)
            self.assertFalse(os.path.exists(dest))
            self.assertFalse(os.path.exists(dest + ".tmp"))

            # OSError after a partial write cleans up the partial temp file.
            with patch.object(
                asset_sync.urllib.request, "urlopen", return_value=_FailingResponse([b"partial"])
            ):
                ok = asset_sync.download_file("https://example.test/blob", dest, None, None)
            self.assertFalse(ok)
            self.assertFalse(os.path.exists(dest))
            self.assertFalse(os.path.exists(dest + ".tmp"))


class TestDownloadMap(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.maps_dir = self.tmp.name
        self.members = {"mini_mu.npy": b"mu-bytes", "mini_gray.txt": b"desat|ms=2.0"}
        self.catalog = _archive_catalog("mini", self.members)

    def _fake_download_from_catalog(self, calls: list[tuple[Any, ...]]):
        """Stand-in for download_file(): writes the catalog archive or loose file."""

        def fake(url: str, dest: str, size: int | None, sha: str | None, progress=None):
            calls.append((url, dest, size, sha))
            for info in self.catalog["maps"].values():
                for filename in info["artifacts"]:
                    if url.endswith("/" + filename):
                        with open(dest, "wb") as fh:
                            fh.write(self.members[filename])
                        return True
            # Archive download: rebuild the zip from the known members.
            _make_zip(dest, self.members)
            return True

        return fake

    def test_archive_download_extract_skip_force_failures_and_verify(self):
        # Archive download: URL/size/sha from the catalog, verified extraction,
        # staging removal and zip cleanup.
        calls: list[tuple[Any, ...]] = []
        progress: list[str] = []
        with patch.object(
            asset_sync, "download_file", side_effect=self._fake_download_from_catalog(calls)
        ):
            ok = asset_sync.download_map(
                "mini",
                self.catalog,
                "owner/repo",
                "maps_v1",
                self.maps_dir,
                progress=progress.append,
            )
        self.assertTrue(ok)
        self.assertEqual(len(calls), 1)
        url, dest, size, sha = calls[0]
        archive = self.catalog["maps"]["mini"]["archive"]
        self.assertEqual(url, "https://github.com/owner/repo/releases/download/maps_v1/mini.zip")
        self.assertEqual(dest, os.path.join(self.maps_dir, "mini.zip"))
        self.assertEqual((size, sha), (archive["size"], archive["sha256"]))
        for filename, payload in self.members.items():
            with open(os.path.join(self.maps_dir, filename), "rb") as fh:
                self.assertEqual(fh.read(), payload)
        self.assertFalse(os.path.exists(os.path.join(self.maps_dir, "mini.zip")))
        self.assertFalse(os.path.exists(os.path.join(self.maps_dir, ".extract_mini")))
        self.assertIn("Extracting mini_mu.npy", progress)
        self.assertIn("Extracted 2 artifacts", progress)

        # verify_map(): matching files pass, unknown maps and missing files fail.
        self.assertTrue(asset_sync.verify_map("mini", self.catalog, self.maps_dir))
        self.assertFalse(asset_sync.verify_map("nope", self.catalog, self.maps_dir))
        os.remove(os.path.join(self.maps_dir, "mini_gray.txt"))
        self.assertFalse(asset_sync.verify_map("mini", self.catalog, self.maps_dir))
        with open(os.path.join(self.maps_dir, "mini_gray.txt"), "wb") as out_fh:
            out_fh.write(self.members["mini_gray.txt"])

        # Present artifacts are skipped (no download) unless force=True.
        progress.clear()
        with patch.object(asset_sync, "download_file", side_effect=AssertionError("no download")):
            ok = asset_sync.download_map(
                "mini", self.catalog, "owner/repo", "v1", self.maps_dir, progress=progress.append
            )
        self.assertTrue(ok)
        self.assertEqual(progress, ["All artifacts already present for 'mini'"])

        calls.clear()
        with patch.object(
            asset_sync, "download_file", side_effect=self._fake_download_from_catalog(calls)
        ):
            ok = asset_sync.download_map(
                "mini", self.catalog, "owner/repo", "v1", self.maps_dir, force=True
            )
        self.assertTrue(ok)
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0][0].endswith("/mini.zip"))

        # A failed archive download installs nothing.
        fresh = os.path.join(self.tmp.name, "fresh")
        os.makedirs(fresh)
        with patch.object(asset_sync, "download_file", return_value=False):
            self.assertFalse(
                asset_sync.download_map("mini", self.catalog, "owner/repo", "v1", fresh)
            )
        self.assertEqual(os.listdir(fresh), [])

        # An archive that misses a catalog member aborts and removes the zip.
        incomplete_dir = os.path.join(self.tmp.name, "incomplete")
        os.makedirs(incomplete_dir)

        def incomplete_zip(url: str, dest: str, _size: int | None, _sha: str | None, progress=None):
            _make_zip(dest, {"mini_mu.npy": self.members["mini_mu.npy"]})
            return True

        with patch.object(asset_sync, "download_file", side_effect=incomplete_zip):
            self.assertFalse(
                asset_sync.download_map("mini", self.catalog, "owner/repo", "v1", incomplete_dir)
            )
        self.assertEqual(os.listdir(incomplete_dir), [])

        # extract_archive() reports missing members and cleans its staging dir.
        zip_path = os.path.join(self.tmp.name, "mini.zip")
        _make_zip(zip_path, {"mini_mu.npy": b"payload"})
        info = {
            "artifacts": {
                "mini_mu.npy": {"size": 7, "sha256": _sha(b"payload")},
                "mini_gray.txt": {"size": 1, "sha256": _sha(b"x")},
            }
        }
        messages: list[str] = []
        extract_dir = os.path.join(self.tmp.name, "extract")
        os.makedirs(extract_dir)
        self.assertFalse(
            asset_sync.extract_archive(
                "mini", info, zip_path, extract_dir, progress=messages.append
            )
        )
        self.assertIn("Extracting mini_mu.npy", messages)
        self.assertTrue(any(msg.startswith("Extract error:") for msg in messages))
        self.assertEqual(os.listdir(extract_dir), [])

    def test_loose_artifact_fallback_and_invalid_map_requests(self):
        loose_dir = os.path.join(self.tmp.name, "loose")
        os.makedirs(loose_dir)
        self.catalog["maps"]["mini"].pop("archive")
        calls: list[tuple[Any, ...]] = []
        with patch.object(
            asset_sync, "download_file", side_effect=self._fake_download_from_catalog(calls)
        ):
            ok = asset_sync.download_map("mini", self.catalog, "owner/repo", "v1", loose_dir)
        self.assertTrue(ok)
        self.assertEqual(
            [c[0] for c in calls],
            [
                "https://github.com/owner/repo/releases/download/v1/mini_mu.npy",
                "https://github.com/owner/repo/releases/download/v1/mini_gray.txt",
            ],
        )

        # Second run: both files exist, so nothing is downloaded and progress says so.
        calls.clear()
        progress: list[str] = []
        with patch.object(
            asset_sync, "download_file", side_effect=self._fake_download_from_catalog(calls)
        ):
            ok = asset_sync.download_map(
                "mini", self.catalog, "owner/repo", "v1", loose_dir, progress=progress.append
            )
        self.assertTrue(ok)
        self.assertEqual(calls, [])
        self.assertEqual(
            progress,
            ["File already exists: mini_mu.npy", "File already exists: mini_gray.txt"],
        )

        # A failing loose download aborts the loop and returns False.
        os.remove(os.path.join(loose_dir, "mini_mu.npy"))
        with patch.object(asset_sync, "download_file", return_value=False) as download:
            ok = asset_sync.download_map("mini", self.catalog, "owner/repo", "v1", loose_dir)
        self.assertFalse(ok)
        download.assert_called_once()

        # Unknown maps and maps without artifacts fail fast.
        self.assertFalse(asset_sync.download_map("nope", self.catalog, "o/r", "v1", loose_dir))
        empty: dict[str, Any] = {"maps": {"empty": {"artifacts": {}}}}
        self.assertFalse(asset_sync.download_map("empty", empty, "o/r", "v1", loose_dir))


if __name__ == "__main__":
    unittest.main()
