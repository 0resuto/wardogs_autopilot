"""Unit tests for the bench markdown report and its plotting helpers.

Plotting is exercised with a fake ``matplotlib``/``pyplot`` injected into
``sys.modules``, so the tests run without matplotlib installed and never touch
the real backend.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from typing import Any
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from autopilot.bench import report as report_mod  # noqa: E402
from autopilot.bench.report import (  # noqa: E402
    json_scalar,
    plot_results,
    swept_keys,
    write_report,
)
from autopilot.bench.runner import RunResult  # noqa: E402


def _result(engine: str = "hybrid", scenario: str = "straight", **kw: Any) -> RunResult:
    base: dict[str, Any] = {
        "engine": engine,
        "scenario": scenario,
        "config": {},
        "frames": 60,
        "localized_pct": 100.0,
        "pos_err_px_mean": 2.0,
        "pos_err_px_median": 1.5,
        "pos_err_px_p95": 4.0,
        "pos_err_px_max": 6.0,
        "pos_err_m_mean": 1.0,
        "heading_err_deg_mean": 0.5,
        "heading_err_deg_max": 1.2,
        "latency_ms_mean": 90.0,
        "latency_ms_p95": 120.0,
        "achieved_fps": 11.1,
        "vote_rejects": 0,
        "holds": 0,
        "anchors": 1,
        "warmup_ms": 12.0,
        "fps": 10.0,
        "speed_mps": 15.0,
        "m_per_px": 0.5,
    }
    base.update(kw)
    return RunResult(**base)


class _FakeAx:
    """Records the pyplot axes calls the report makes."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def bar(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("bar", args, kwargs))

    def plot(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("plot", args, kwargs))

    def set_xlabel(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("set_xlabel", args, kwargs))

    def set_ylabel(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("set_ylabel", args, kwargs))

    def set_title(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("set_title", args, kwargs))

    def grid(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("grid", args, kwargs))

    def legend(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("legend", args, kwargs))

    def names(self) -> list[str]:
        return [name for name, _args, _kwargs in self.calls]

    def first(self, name: str) -> tuple[tuple[Any, ...], dict[str, Any]]:
        for call_name, args, kwargs in self.calls:
            if call_name == name:
                return args, kwargs
        raise AssertionError(f"{name} was never called")


class _FakeFig:
    def __init__(self, ax: _FakeAx) -> None:
        self.ax = ax
        self.saved: list[str] = []
        self.closed = False

    def savefig(self, path: str, **_kwargs: Any) -> None:
        self.saved.append(path)
        with open(path, "wb") as fh:
            fh.write(b"fake-png")


class _FakePyplot:
    def __init__(self) -> None:
        self.figures: list[_FakeFig] = []

    def subplots(self, **_kwargs: Any) -> tuple[_FakeFig, _FakeAx]:
        ax = _FakeAx()
        fig = _FakeFig(ax)
        self.figures.append(fig)
        return fig, ax

    def close(self, fig: _FakeFig) -> None:
        fig.closed = True


class _FakeMatplotlib(types.ModuleType):
    def __init__(self, plt: _FakePyplot) -> None:
        super().__init__("matplotlib")
        self.pyplot = plt
        self.backends: list[str] = []
        self.__path__ = []  # mark as a package so "import matplotlib.pyplot" resolves

    def use(self, backend: str) -> None:
        self.backends.append(backend)


class TestReportFormatting(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _write(self, results: list[RunResult], meta: dict[str, Any] | None = None) -> str:
        path = write_report(results, os.path.join(self.tmp.name, "out", "report.md"), meta or {})
        with open(path, encoding="utf-8") as fh:
            return fh.read()

    def test_report_formatting_ordering_rejects_and_parent_directories(self):
        self.assertEqual(json_scalar(None), "-")
        self.assertEqual(json_scalar(2.0), "2")
        self.assertEqual(json_scalar(2.5), "2.5")
        self.assertEqual(json_scalar("abc"), "abc")

        values = ["text", "10", "-", "2", "2.5", "1"]
        self.assertEqual(
            sorted(values, key=report_mod._value_sort_key), ["-", "1", "2", "2.5", "10", "text"]
        )
        self.assertEqual(report_mod._mean([]), 0.0)
        self.assertEqual(report_mod._mean([1.0, 3.0]), 2.0)
        self.assertEqual(
            report_mod._config_key({"b": 1, "a": 2}), json.dumps({"a": 2, "b": 1}, sort_keys=True)
        )

        # Missing meta keys fall back to placeholders; engines follow ENGINES
        # order first, then unknown engine names alphabetically.
        results = [
            _result("solo", "custom-scen"),
            _result("hybrid", "turns"),
            _result("hybrid", "hidden", config={"alpha": 0.5}),
            _result("hybrid", "straight"),
        ]
        text = self._write(results, meta={})
        self.assertIn("- map: `?`", text)
        self.assertIn("- generated: ", text)
        self.assertNotIn("generated: None", text)
        self.assertIn("- mode: quick", text)
        self.assertIn("- engines: hybrid, solo", text)
        self.assertIn("- scenarios: custom-scen, hidden, straight, turns", text)
        self.assertIn("- frames/scenario: ?   fps: ?   speed: ? m/s", text)
        self.assertIn("- map scale: ? m/px", text)
        self.assertLess(text.index("## hybrid"), text.index("## solo"))
        # Only default-config runs get rows in the per-engine table.
        rows = [line for line in text.splitlines() if line.startswith("| ") and "_" not in line]
        self.assertTrue(any(line.startswith("| straight |") for line in rows))
        self.assertTrue(any(line.startswith("| turns |") for line in rows))
        self.assertFalse(any(line.startswith("| hidden |") for line in rows))
        self.assertIn("top rejects: none", text)
        self.assertIn("| scenario | fps | speed | loc% | err px |", text)

        # Swept key with unset, numeric and text values: unset sorts first,
        # numbers numerically, text last.
        sweep = [
            _result("hybrid", "a", config={"mode": None}),
            _result("hybrid", "b", config={"mode": 2.0}),
            _result("hybrid", "c", config={"mode": "text"}),
            _result("hybrid", "d", config={"mode": 1.0}),
        ]
        text = self._write(sweep)
        self.assertIn("### hybrid: mode", text)
        self.assertIn("mean over 4 distinct value(s)", text)
        section = text.split("### hybrid: mode", 1)[1]
        rows = [
            line for line in section.splitlines() if line.startswith("| ") and "---" not in line
        ]
        self.assertEqual([row.split("|")[1].strip() for row in rows[1:]], ["-", "1", "2", "text"])
        self.assertEqual(swept_keys(sweep, "hybrid"), ["mode"])
        self.assertEqual(swept_keys(sweep, "solo"), [])
        self.assertEqual(swept_keys(sweep[:1], "hybrid"), [])

        # Reject reasons rank by count descending, then name, capped at five.
        rejects = [
            _result(
                "hybrid",
                "a",
                reject_reasons={"b": 3, "a": 5, "c": 9, "d": 1, "e": 2, "f": 3, "g": 4},
            ),
            _result("hybrid", "b", reject_reasons={"b": 2}),
        ]
        text = self._write(rejects)
        self.assertIn("top rejects: `c` 9, `a` 5, `b` 5, `g` 4, `f` 3", text)
        self.assertNotIn("`e` 2", text)
        self.assertNotIn("`d` 1", text)

        # Missing parent directories are created; an empty run list is noted.
        target = os.path.join(self.tmp.name, "deep", "nested", "report.md")
        self.assertEqual(write_report([], target, {"map": "mini"}), target)
        with open(target, encoding="utf-8") as fh:
            self.assertIn("_no runs were recorded_", fh.read())


class TestPlotResults(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out_dir = os.path.join(self.tmp.name, "plots")
        self.plt = _FakePyplot()
        self.mpl = _FakeMatplotlib(self.plt)

    def _patched_modules(self):
        return patch.dict(sys.modules, {"matplotlib": self.mpl, "matplotlib.pyplot": self.plt})

    def _plot(self, results: list[RunResult], out_dir: str | None = None) -> list[str]:
        with self._patched_modules():
            return plot_results(results, out_dir or self.out_dir)

    def test_plot_results_renders_latency_param_and_fps_figures(self):
        results = [
            _result("hybrid", "straight", config={"ransac_px": 2.0}, fps=10.0),
            _result("hybrid", "turns", config={"ransac_px": 3.0}, fps=20.0, latency_ms_mean=70.0),
            _result(
                "hybrid",
                "straight",
                config={"ransac_px": 4.0, "smooth_alpha": 0.5},
                fps=20.0,
                pos_err_px_mean=4.0,
            ),
        ]

        written = self._plot(results)

        self.assertEqual(self.mpl.backends, ["Agg"])
        self.assertEqual(
            [os.path.basename(p) for p in written],
            [
                "latency_by_engine.png",
                "error_vs_param_hybrid_ransac_px.png",
                "success_vs_fps.png",
            ],
        )
        for path in written:
            self.assertTrue(os.path.exists(path), path)
            self.assertTrue(path.startswith(self.out_dir))
        self.assertEqual(len(self.plt.figures), 3)
        self.assertTrue(all(fig.closed for fig in self.plt.figures))

        # Latency bar: one bar per engine, default config (majority / first on
        # ties) mean latency, blue colour and a title.
        latency_ax = self.plt.figures[0].ax
        bar_args, bar_kwargs = latency_ax.first("bar")
        self.assertEqual(bar_args[0], ["hybrid"])
        self.assertEqual(bar_args[1], [90.0])
        self.assertEqual(bar_kwargs["color"], "#4c8bf5")
        self.assertIn("set_title", latency_ax.names())

        # Parameter curve: one point per swept numeric value, mean position error.
        param_ax = self.plt.figures[1].ax
        plot_args, _ = param_ax.first("plot")
        self.assertEqual(plot_args[0], [2.0, 3.0, 4.0])
        self.assertEqual(plot_args[1], [2.0, 2.0, 4.0])
        self.assertEqual(param_ax.first("set_xlabel")[0], ("ransac_px",))

        # Success vs fps: localized_pct averaged per fps value with a legend.
        fps_ax = self.plt.figures[2].ax
        fps_args, fps_kwargs = fps_ax.first("plot")
        self.assertEqual(fps_args[0], [10.0, 20.0])
        self.assertEqual(fps_args[1], [100.0, 100.0])
        self.assertEqual(fps_kwargs["label"], "hybrid")
        self.assertIn("legend", fps_ax.names())

    def test_plot_results_skips_unvaried_param_fps_and_empty_runs(self):
        # A None swept value is skipped in the parameter curve.
        mixed = [
            _result("hybrid", "a", config={"ransac_px": None}),
            _result("hybrid", "b", config={"ransac_px": 2.0}),
            _result("hybrid", "c", config={"ransac_px": 3.0}),
        ]
        written = self._plot(mixed)
        self.assertEqual(
            [os.path.basename(p) for p in written],
            ["latency_by_engine.png", "error_vs_param_hybrid_ransac_px.png"],
        )

        # No swept keys and a single fps value: only the latency figure is saved;
        # the empty fps figure is closed without saving.
        self.plt.figures.clear()
        flat = [
            _result("hybrid", "straight", fps=10.0),
            _result("hybrid", "turns", fps=10.0),
        ]
        written = self._plot(flat)
        self.assertEqual([os.path.basename(p) for p in written], ["latency_by_engine.png"])
        self.assertEqual(len(self.plt.figures), 2)
        self.assertTrue(all(fig.closed for fig in self.plt.figures))
        self.assertEqual(self.plt.figures[1].saved, [])

        # No results: no figures, but the output directory exists and is empty.
        empty_dir = os.path.join(self.tmp.name, "empty-plots")
        self.plt.figures.clear()
        self.assertEqual(self._plot([], empty_dir), [])
        self.assertEqual(self.plt.figures, [])
        self.assertEqual(os.listdir(empty_dir), [])


if __name__ == "__main__":
    unittest.main()
