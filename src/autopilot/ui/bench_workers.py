"""Benchmark workers, plan expansion and sweep-row helpers (PySide6).

`BenchPlan` expands the selected engines x scenarios x OAT configs without any
Qt or map access. `ProbeWorker` and `BenchWorker` run the engine availability
probe and the benchmark cases off the GUI thread, streaming results back
through signals; `_SweepRow` is one editable sweep line of the window.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

from ..bench import (
    BenchSkip,
    FrameRecord,
    RunResult,
    Scenario,
    ScenarioSpec,
    available_engines,
    config_hash,
    expand_oat,
    load_inputs,
    param_registry,
    parse_sweep,
    run_case,
)
from .icons import icon
from .param_tips import summary_for, tip_for


def charts_available() -> bool:
    """QtCharts ships with PySide6, but its absence must not break the studio."""
    try:
        import PySide6.QtCharts  # noqa: F401
    except ImportError:
        return False
    return True


def param_hint(engine: str) -> str:
    """Tooltip listing the keys one engine can be swept over and what they do."""
    registry = param_registry(engine)
    if not registry:
        return "no sweepable parameters for this engine"
    lines = ["Sweepable keys (add them in the sweep card below):"]
    lines += [f"- {key}: {summary_for(key, spec.label)}" for key, spec in registry.items()]
    return "\n".join(lines)


def config_label(config: dict[str, Any]) -> str:
    """`a=1 b=2` for the table cell / log line (empty for the shipped config)."""
    return " ".join("%s=%s" % (k, config[k]) for k in sorted(config))


def record_key(result: RunResult) -> str:
    """Stable id of one run, used to pair a result with its per-frame records."""
    return "%s|%s|%s" % (result.engine, result.scenario, config_hash(result.config))


@dataclass
class BenchPlan:
    """What to run: engines x scenarios x OAT configs (no Qt, no map access)."""

    engines: list[str] = field(default_factory=list)
    specs: list[ScenarioSpec] = field(default_factory=list)
    sweeps: list[tuple[str, list[Any]]] = field(default_factory=list)

    def job_count(self) -> int:
        """Upper bound on the number of cases (empty configs count as one)."""
        configs = max(1, len(expand_oat(self.sweeps, {})))
        return len(self.engines) * len(self.specs) * configs

    def jobs(self, scenarios: dict[str, Scenario]) -> list[tuple[str, Scenario, dict[str, Any]]]:
        """`(engine, scenario, config)` triples in a stable, reproducible order.

        A sweep of engine A's keys must not leak into engine B's runs, so each
        config is filtered down to the keys that engine's registry knows.
        """
        configs = expand_oat(self.sweeps, {})
        out: list[tuple[str, Scenario, dict[str, Any]]] = []
        for engine in self.engines:
            known = param_registry(engine)
            for spec in self.specs:
                scenario = scenarios[spec.name]
                for config in configs:
                    out.append((engine, scenario, {k: v for k, v in config.items() if k in known}))
        return out


class ProbeWorker(QThread):
    """Asks `available_engines` off the GUI thread (the index load is slow)."""

    done = Signal(object, str)

    def __init__(
        self,
        map_name: str,
        probe: Callable[[str], list[str]] | None = None,
    ) -> None:
        super().__init__()
        self.map_name = str(map_name)
        self.probe = probe or available_engines

    def run(self) -> None:
        try:
            self.done.emit(list(self.probe(self.map_name)), "")
        except Exception as exc:  # noqa: BLE001 - an unreadable index is a skip
            self.done.emit([], f"{type(exc).__name__}: {exc}")


class BenchWorker(QThread):
    """Runs the bench plan off the GUI thread and streams the results back.

    The map assets are loaded and the frames rendered once, inside the thread, so
    the GUI never blocks and the locator singletons are only touched by this one
    thread while a run is in flight. Stopping is checked between cases, so the
    in-flight case always finishes and reports.
    """

    progress = Signal(int, int)
    result = Signal(object)
    failed = Signal(str)
    runs_finished = Signal()

    def __init__(
        self,
        plan: BenchPlan,
        map_name: str,
        budget: float = 3.0,
        runner: Callable[..., tuple[RunResult, list[FrameRecord]]] = run_case,
        loader: Callable[[str], Any] | None = None,
    ) -> None:
        super().__init__()
        self.plan = plan
        self.map_name = str(map_name)
        self.budget = float(budget)
        self.runner = runner
        self.loader = loader or load_inputs
        self.records: dict[str, list[FrameRecord]] = {}
        self._stop = threading.Event()

    def request_stop(self) -> None:
        """Ask the worker to stop after the case it is currently inside."""
        self._stop.set()

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    def prepare(self) -> list[tuple[str, Scenario, dict[str, Any]]]:
        """Load the map assets and render the frames. Raises `BenchSkip`."""
        inputs = self.loader(self.map_name)
        scenarios = {spec.name: inputs.render(spec) for spec in self.plan.specs}
        return self.plan.jobs(scenarios)

    def run(self) -> None:
        total = self.plan.job_count()
        self.progress.emit(0, total)
        try:
            try:
                jobs = self.prepare()
            except BenchSkip as exc:
                self.failed.emit("skip: %s" % exc)
                return
            except Exception as exc:  # noqa: BLE001 - a broken asset is a message
                self.failed.emit("cannot start: %s: %s" % (type(exc).__name__, exc))
                return
            self.progress.emit(0, len(jobs))
            for done, (engine, scenario, config) in enumerate(jobs, start=1):
                if self._stop.is_set():
                    self.failed.emit("stopped after %d/%d case(s)" % (done - 1, len(jobs)))
                    break
                label = "%s/%s%s" % (
                    engine,
                    scenario.spec.name,
                    (" " + config_label(config)) if config else "",
                )
                try:
                    result, records = self.runner(
                        engine, scenario, config, self.map_name, budget=self.budget
                    )
                except Exception as exc:  # noqa: BLE001 - one case must not kill the thread
                    self.failed.emit("%s: %s: %s" % (label, type(exc).__name__, exc))
                    continue
                self.records[record_key(result)] = list(records)
                self.result.emit(result)
                self.progress.emit(done, len(jobs))
        finally:
            self.runs_finished.emit()


class _SweepRow:
    """One `key = values` line of the sweep card, with its own remove button."""

    def __init__(
        self,
        parent: QWidget,
        keys: Sequence[str],
        key: str,
        values: str,
        on_remove: Callable[[_SweepRow], None],
    ) -> None:
        self._on_remove = on_remove
        self.widget = QWidget(parent)
        self.key_box = QComboBox(self.widget)
        self.key_box.addItems(list(keys))
        self.key_box.setCurrentText(key)
        self.key_box.setToolTip(tip_for(key))
        self.key_box.currentTextChanged.connect(
            lambda selected: self.key_box.setToolTip(tip_for(selected))
        )
        self.value_box = QLineEdit(values, self.widget)

        drop = QPushButton(self.widget)
        drop.setIcon(icon("x"))
        drop.setFixedWidth(30)
        drop.setToolTip("Remove this sweep row")
        drop.clicked.connect(self._remove)

        row = QHBoxLayout(self.widget)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.key_box, 1)
        row.addWidget(QLabel("=", self.widget))
        row.addWidget(self.value_box, 1)
        row.addWidget(drop)

    def _remove(self) -> None:
        self._on_remove(self)

    def spec(self) -> tuple[str, list[Any]] | None:
        """`(key, values)` when the row parses, else None (it is ignored)."""
        key = self.key_box.currentText()
        raw = self.value_box.text().strip()
        if not key or not raw:
            return None
        try:
            return parse_sweep("%s=%s" % (key, raw))
        except ValueError:
            return None
