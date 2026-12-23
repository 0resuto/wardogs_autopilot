"""Interactive benchmark window (PySide6): synthetic runs over the real engine.

The window is a thin shell over `autopilot.bench`: it collects a selection of
engines, scenarios, rates and OAT sweep rows, then a worker thread runs the same
`runner.run_case` calls the CLI runs and streams the `RunResult`s into a table
while two QtCharts views update.

Every piece of bench work happens off the GUI thread. `run_case` drives the
locator singletons (map, engine, feature index), which the studio thread must not
touch while a run is in flight, and both the engine availability probe and the
frame rendering are slow enough to freeze the UI. The worker threads and the
plan live in `bench_workers.py`, the widget construction in `bench_ui.py`, and
result export in `bench_export.py`.

The window is non-modal and opens from the Logs section, because that section
owns every control that writes into `output/`.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from PySide6.QtCharts import QBarSet, QLineSeries
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QTableWidgetItem, QWidget

from ..bench import (
    ENGINES,
    SCENARIO_NAMES,
    FrameRecord,
    RunResult,
    available_engines,
    load_inputs,
    param_registry,
    parse_sweep,
    run_case,
    spec_for,
)
from . import bench_export
from .bench_export import _fmt
from .bench_ui import _COLUMNS, SCENARIO_HINTS, BenchUiMixin
from .bench_workers import (
    BenchPlan,
    BenchWorker,
    ProbeWorker,
    _SweepRow,
    charts_available,
    config_label,
    param_hint,
    record_key,
)
from .theme import BLUE, GREEN, RED, TEXT_DIM, TEXT_MUTED, YELLOW

__all__ = [
    "BenchPlan",
    "BenchWindow",
    "BenchWorker",
    "ProbeWorker",
    "SCENARIO_HINTS",
    "charts_available",
    "config_label",
    "param_hint",
    "record_key",
]

#: Columns shown with 2 decimals (everything else is an int or a label).
_FLOAT_COLUMNS = frozenset(
    {
        "localized_pct",
        "pos_err_px_mean",
        "pos_err_px_p95",
        "pos_err_m_mean",
        "heading_err_deg_mean",
        "latency_ms_mean",
        "achieved_fps",
    }
)

#: How long the close handler and worker joins wait for an in-flight thread.
_CLOSE_WAIT_MS = 15000


class BenchWindow(BenchUiMixin, QWidget):
    """Non-modal window: pick engines/scenarios/rates, sweep, run, export."""

    def __init__(
        self,
        parent: QWidget | None = None,
        map_name: str | None = None,
        runner: Callable[..., tuple[RunResult, list[FrameRecord]]] = run_case,
        probe: Callable[[str], list[str]] | None = None,
        loader: Callable[[str], Any] | None = None,
    ) -> None:
        super().__init__(None)  # top-level window: the studio keeps running
        self._parent_ref = parent  # kept so the window can reach the studio later
        self.setWindowTitle("Localization benchmark")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.resize(1180, 740)

        self.runner = runner
        self.loader = loader or load_inputs
        self.map_name = str(map_name or self._config_map())
        self.results: list[RunResult] = []
        self.records: dict[str, list[FrameRecord]] = {}
        self.worker: BenchWorker | None = None
        self._probe: ProbeWorker | None = None
        self.sweep_rows: list[_SweepRow] = []
        self.available: list[str] = []

        self._build_ui()
        self._probe_engines(probe or available_engines)

    @staticmethod
    def _config_map() -> str:
        """The map the studio is configured for (read once, never written)."""
        from ..common.config import AppConfig

        return str(AppConfig().map.name)

    # ------------------------------------------------------------- selection

    def _probe_engines(self, probe: Callable[[str], list[str]]) -> None:
        """Ask which engines can run here, without blocking the studio thread."""
        self._say("probing engines...", TEXT_DIM)
        self._probe = ProbeWorker(self.map_name, probe)
        self._probe.done.connect(self._apply_probe)
        self._probe.start()

    def _apply_probe(self, usable: object, error: str = "") -> None:
        """Tick the engines that can run here; name the ones that cannot."""
        names = {str(name) for name in usable} if isinstance(usable, (list, tuple, set)) else set()
        self.available = [e for e in ENGINES if e in names]
        for engine, ck in self.engine_boxes.items():
            ok = engine in self.available
            ck.setEnabled(ok)
            ck.setChecked(ok)
            ck.setToolTip(param_hint(engine) if ok else "not available for this map")
        probe = self._probe
        if probe is not None:
            # `done` is emitted at the end of `run()`, before the native thread
            # has fully exited: join it before dropping the QThread wrapper.
            probe.wait(_CLOSE_WAIT_MS)
        self._probe = None
        if error:
            self._say("engine probe failed: %s" % error, YELLOW)
            return
        missing = [e for e in ENGINES if e not in self.available]
        self._say("unavailable: %s" % ", ".join(missing) if missing else "ready", TEXT_DIM)
        self._update_buttons()

    def selected_engines(self) -> list[str]:
        return [e for e in ENGINES if self.engine_boxes[e].isChecked()]

    def selected_scenarios(self) -> list[str]:
        return [s for s in SCENARIO_NAMES if self.scenario_boxes[s].isChecked()]

    def sweep_specs(self) -> list[tuple[str, list[Any]]]:
        """The complete sweep rows as `(key, values)`; broken rows are skipped."""
        specs = (row.spec() for row in self.sweep_rows)
        return [spec for spec in specs if spec is not None]

    def add_sweep_row(self) -> None:
        key = self.sweep_key.currentText()
        raw = self.sweep_values.text().strip()
        if not key or not raw:
            self._say("pick a key and at least one value first", YELLOW)
            return
        try:
            parse_sweep("%s=%s" % (key, raw))
        except ValueError as exc:
            self._say(str(exc), RED)
            return
        row = _SweepRow(self, list(param_registry()), key, raw, self.remove_sweep_row)
        self.sweep_rows.append(row)
        self.sweep_box.addWidget(row.widget)
        self._refresh_sweep_label()
        self._update_buttons()

    def remove_sweep_row(self, row: _SweepRow) -> None:
        """Drop a sweep row (its remove button calls this, then deletes it)."""
        self.sweep_rows = [r for r in self.sweep_rows if r is not row]
        self.sweep_box.removeWidget(row.widget)
        row.widget.deleteLater()
        self._refresh_sweep_label()
        self._update_buttons()

    def _refresh_sweep_label(self) -> None:
        specs = self.sweep_specs()
        self.sweep_list_lbl.setText(
            "sweeping: %s"
            % ", ".join("%s=%s" % (k, ",".join(_fmt(v) for v in vs)) for k, vs in specs)
            if specs
            else "no sweeps - every engine runs with the shipped config"
        )

    def _on_mode_changed(self, _checked: bool = False) -> None:
        full = self.full_radio.isChecked()
        self.frames_spin.setValue(150 if full else 60)
        self._refresh_budget()
        self._update_buttons()

    def _refresh_budget(self) -> None:
        """Quick = one rate; Full = the CLI's fps 10/30 x 10/20 m/s matrix."""
        full = self.full_radio.isChecked()
        self.fps_spin.setEnabled(not full)
        self.speed_spin.setEnabled(not full)
        if full:
            self.fps_spin.setValue(10)
            self.speed_spin.setValue(10)

    def rates(self) -> list[tuple[float, float]]:
        """The (fps, speed) pairs to run: the Full matrix, or the single pair."""
        fps, speed = float(self.fps_spin.value()), float(self.speed_spin.value())
        if not self.full_radio.isChecked():
            return [(fps, speed)]
        return [(f, s) for f in (10.0, 30.0) for s in (10.0, 20.0)]

    def _job_count(self) -> int:
        names = self.selected_scenarios()
        if not names or not self.selected_engines():
            return 0
        specs = [
            spec_for(name, frames=int(self.frames_spin.value()), fps=fps, speed_mps=speed)
            for fps, speed in self.rates()
            for name in names
        ]
        return BenchPlan(
            engines=self.selected_engines(), specs=specs, sweeps=self.sweep_specs()
        ).job_count()

    def _plan(self) -> BenchPlan:
        """Snapshot the current selection as a `BenchPlan` (no map access)."""
        frames = int(self.frames_spin.value())
        specs = [
            spec_for(name, frames=frames, fps=fps, speed_mps=speed)
            for fps, speed in self.rates()
            for name in self.selected_scenarios()
        ]
        return BenchPlan(engines=self.selected_engines(), specs=specs, sweeps=self.sweep_specs())

    def _update_buttons(self, *_args: object) -> None:
        if not hasattr(self, "run_btn"):  # still assembling the UI
            return
        running = self.worker is not None
        self.run_btn.setEnabled(not running and self._job_count() > 0)
        self.stop_btn.setEnabled(running)
        self.export_btn.setEnabled(bool(self.results))

    def _say(self, text: str, color: str = TEXT_MUTED) -> None:
        self.status_lbl.setText(text)
        self.status_lbl.setStyleSheet(f"color: {color}; font-size: 9pt;")

    # ------------------------------------------------------------------ run

    def make_worker(self, plan: BenchPlan) -> BenchWorker:
        worker = BenchWorker(plan, self.map_name, runner=self.runner, loader=self.loader)
        worker.progress.connect(self._on_progress)
        worker.result.connect(self._on_result)
        worker.failed.connect(lambda msg: self._say(msg, YELLOW))
        worker.runs_finished.connect(self._on_finished)
        return worker

    def start_run(self) -> None:
        if self.worker is not None:
            return
        plan = self._plan()
        if not plan.engines or not plan.specs:
            self._say("nothing to run: tick at least one engine and one scenario", YELLOW)
            return
        self.results = []
        self.records = {}
        self.table.setRowCount(0)
        self.progress.setRange(0, max(1, plan.job_count()))
        self.progress.setValue(0)
        if self.charts_ok:
            self._clear_latency()
            for series in self.error_series:
                self.error_chart.removeSeries(series)
            self.error_series = []

        self.worker = self.make_worker(plan)
        self._update_buttons()
        self._say("running %d case(s)..." % plan.job_count(), BLUE)
        self.worker.start()

    def stop_run(self) -> None:
        if self.worker is None:
            return
        self.worker.request_stop()
        self.stop_btn.setEnabled(False)
        self._say("stopping after the current case...", YELLOW)

    def _on_progress(self, done: int, total: int) -> None:
        self.progress.setRange(0, max(1, total))
        self.progress.setValue(done)

    def _on_result(self, result: object) -> None:
        if not isinstance(result, RunResult):
            return
        self.results.append(result)
        self._append_row(result)
        self._update_charts()
        self._update_buttons()

    def _on_finished(self) -> None:
        worker = self.worker
        if worker is not None:
            self.records = dict(worker.records)
            # `runs_finished` is emitted at the end of `run()`, before the native
            # thread has fully exited: join it before dropping the QThread wrapper.
            worker.wait(_CLOSE_WAIT_MS)
        self.worker = None
        self._update_buttons()
        self._say(
            "%d run(s) done" % len(self.results) if self.results else "no runs completed",
            GREEN if self.results else YELLOW,
        )

    # ---------------------------------------------------------------- table

    def _append_row(self, result: RunResult) -> None:
        table = self.table
        # Sorting must be off while a row is filled in: every `setItem` would
        # otherwise re-sort the view and the remaining cells land on another row.
        sorting = table.isSortingEnabled()
        table.setSortingEnabled(False)
        try:
            row = table.rowCount()
            table.insertRow(row)
            for col, (_title, key) in enumerate(_COLUMNS):
                table.setItem(row, col, self._cell(result, key))
        finally:
            table.setSortingEnabled(sorting)
        table.resizeRowsToContents()

    @staticmethod
    def _cell(result: RunResult, key: str | None) -> QTableWidgetItem:
        if key is None:
            item = QTableWidgetItem(config_label(result.config) or "-")
            item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            return item
        value = getattr(result, key)
        if isinstance(value, str):
            # `setData` rewrites the text for a numeric role, so a string cell
            # keeps its label exactly as given.
            item = QTableWidgetItem(value)
            item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            return item
        # Numeric cells sort numerically: `setData(EditRole, ...)` is both what
        # the delegate paints and what the header sort compares.
        item = QTableWidgetItem()
        item.setData(
            Qt.ItemDataRole.EditRole, float(value) if key in _FLOAT_COLUMNS else int(value)
        )
        item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return item

    def _clear_latency(self) -> None:
        for bar_set in self.latency_sets.values():
            bar_set.remove(0, bar_set.count())
            self.latency_series.remove(bar_set)
        self.latency_sets = {}
        while self.latency_axis_x.count():
            self.latency_axis_x.remove(self.latency_axis_x.at(0))

    def _update_charts(self) -> None:
        if not getattr(self, "charts_ok", False):
            return
        by_engine: dict[str, list[float]] = {}
        for res in self.results:
            by_engine.setdefault(res.engine, []).append(float(res.latency_ms_mean))
        self._clear_latency()
        means: list[float] = []
        for engine in ENGINES:
            if engine not in by_engine:
                continue
            mean = sum(by_engine[engine]) / len(by_engine[engine])
            means.append(mean)
            bar_set = QBarSet(engine)
            bar_set.setColor(QColor(BLUE))
            bar_set.append(mean)
            self.latency_series.append(bar_set)
            self.latency_sets[engine] = bar_set
            self.latency_axis_x.append(engine)
        self.latency_axis_y.setRange(0.0, (max(means) if means else 1.0) * 1.2 + 1.0)

        for series in self.error_series:
            self.error_chart.removeSeries(series)
        self.error_series = []
        xs: list[float] = []
        ys: list[float] = []
        for key in sorted({k for res in self.results for k in res.config}):
            points = sorted(
                (float(res.config[key]), float(res.pos_err_px_mean))
                for res in self.results
                if key in res.config
            )
            if len({p[0] for p in points}) < 2:
                continue
            series = QLineSeries()
            series.setName(key)
            for x, y in points:
                series.append(x, y)
            series.attachAxis(self.error_axis_x)
            series.attachAxis(self.error_axis_y)
            self.error_chart.addSeries(series)
            self.error_series.append(series)
            xs.extend(p[0] for p in points)
            ys.extend(p[1] for p in points)
        if self.error_series and xs:
            self.error_axis_x.setRange(min(xs), max(xs))
            self.error_axis_y.setRange(0.0, max(ys) * 1.2 + 1.0)
            self.error_chart.legend().setVisible(True)

    # -------------------------------------------------------------- export

    def export_results(self) -> None:
        """Ask for a directory and write the CSV/report/per-frame files there."""
        bench_export.export_results(self, self.results, self.write_export, self._say)

    def write_export(self, out_dir: str) -> str:
        """Write results.csv, report.md and per_frame/*.jsonl; returns the report."""
        return bench_export.write_export(out_dir, self.results, self.records, self._export_meta)

    def _export_meta(self) -> dict[str, Any]:
        return {
            "map": self.map_name,
            "mode": "full" if self.full_radio.isChecked() else "quick",
            "engines": self.selected_engines(),
            "scenarios": self.selected_scenarios(),
            "frames": int(self.frames_spin.value()),
            "fps": ",".join("%g" % fps for fps, _ in self.rates()),
            "speed_mps": ",".join("%g" % speed for _, speed in self.rates()),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    # -------------------------------------------------------------- closing

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt naming
        """Never destroy a QThread that is still inside `run_case`."""
        if self._probe is not None:
            if not self._probe.wait(_CLOSE_WAIT_MS):
                self._say("engine probe is still running - try again", YELLOW)
                event.ignore()
                return
            self._probe = None
        worker = self.worker
        if worker is not None:
            worker.request_stop()
            if not worker.wait(_CLOSE_WAIT_MS):
                self._say("a case is still running - press Stop, then close", YELLOW)
                event.ignore()
                return
        super().closeEvent(event)
