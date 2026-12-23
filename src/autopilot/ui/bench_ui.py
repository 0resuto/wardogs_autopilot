"""Widget-construction mixin for the benchmark window (PySide6).

Builds the engine/scenario/budget cards, the sweep card, the results table and
the two QtCharts views (`charts_available()` guards the optional QtCharts
import). The selection, run and export logic stays on `BenchWindow`.
"""

from __future__ import annotations

from PySide6.QtCharts import (
    QBarCategoryAxis,
    QBarSeries,
    QBarSet,
    QChart,
    QChartView,
    QLineSeries,
    QValueAxis,
)
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from ..bench import ENGINES, SCENARIO_NAMES, param_registry
from .bench_base import BenchWindowBase
from .bench_workers import charts_available, param_hint
from .icons import icon
from .param_tips import tip_for
from .theme import TEXT_DIM, TEXT_MUTED, YELLOW

#: Table columns: (header, RunResult attribute; None = a computed cell).
_COLUMNS: tuple[tuple[str, str | None], ...] = (
    ("engine", "engine"),
    ("scenario", "scenario"),
    ("config", None),
    ("loc%", "localized_pct"),
    ("err px", "pos_err_px_mean"),
    ("p95 px", "pos_err_px_p95"),
    ("err m", "pos_err_m_mean"),
    ("th deg", "heading_err_deg_mean"),
    ("ms", "latency_ms_mean"),
    ("fps", "achieved_fps"),
    ("vote", "vote_rejects"),
    ("hold", "holds"),
    ("anch", "anchors"),
)

#: Short descriptions of the curated scenarios (shown as tooltips).
SCENARIO_HINTS = {
    "straight": "constant heading - baseline precision and latency",
    "turns": "straight, then a constant yaw rate - steering-like motion",
    "mixed_s": "straight, then the yaw sign flips every 2 s - heading sweep",
    "void": "turns plus flat frames at 20/35/50 - hold and recovery",
}


class BenchUiMixin(BenchWindowBase):
    """Builds the benchmark window widgets (cards, table and charts)."""

    # ------------------------------------------------------------------- UI

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        head = QHBoxLayout()
        map_lbl = QLabel("map: %s" % self.map_name, self)
        map_lbl.setStyleSheet(f"color: {TEXT_DIM}; font-size: 9pt;")
        head.addWidget(map_lbl)
        head.addStretch()
        self.status_lbl = QLabel("idle", self)
        self.status_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 9pt;")
        head.addWidget(self.status_lbl)
        root.addLayout(head)

        controls = QHBoxLayout()
        controls.setSpacing(10)
        controls.addWidget(self._engine_card(), 1)
        controls.addWidget(self._scenario_card(), 1)
        controls.addWidget(self._budget_card(), 1)
        root.addLayout(controls)

        root.addWidget(self._sweep_card())

        actions = QHBoxLayout()
        self.run_btn = QPushButton("Run", self)
        self.run_btn.setIcon(icon("play"))
        self.run_btn.setToolTip("Run the selected engines x scenarios x sweep values")
        self.run_btn.clicked.connect(self.start_run)
        actions.addWidget(self.run_btn)

        self.stop_btn = QPushButton("Stop", self)
        self.stop_btn.setIcon(icon("stop"))
        self.stop_btn.setToolTip("Stop after the case that is in flight")
        self.stop_btn.clicked.connect(self.stop_run)
        actions.addWidget(self.stop_btn)

        self.export_btn = QPushButton("Export", self)
        self.export_btn.setIcon(icon("folder"))
        self.export_btn.setToolTip("Write results.csv, report.md and per_frame/*.jsonl")
        self.export_btn.clicked.connect(self.export_results)
        actions.addWidget(self.export_btn)
        actions.addStretch()
        root.addLayout(actions)

        self.progress = QProgressBar(self)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setFormat("%v / %m")
        root.addWidget(self.progress)

        bottom = QHBoxLayout()
        bottom.addWidget(self._table(), 3)
        bottom.addWidget(self._charts(), 2)
        root.addLayout(bottom, 1)

    def _engine_card(self) -> QGroupBox:
        card = QGroupBox("Engines", self)
        box = QVBoxLayout(card)
        self.engine_boxes: dict[str, QCheckBox] = {}
        for engine in ENGINES:
            ck = QCheckBox(engine, card)
            ck.setEnabled(False)  # enabled by _apply_probe()
            ck.setToolTip(param_hint(engine))
            ck.toggled.connect(self._update_buttons)
            box.addWidget(ck)
            self.engine_boxes[engine] = ck
        box.addStretch()
        return card

    def _scenario_card(self) -> QGroupBox:
        card = QGroupBox("Scenarios", self)
        box = QVBoxLayout(card)
        self.scenario_boxes: dict[str, QCheckBox] = {}
        for name in SCENARIO_NAMES:
            ck = QCheckBox(name, card)
            ck.setToolTip(SCENARIO_HINTS.get(name, ""))
            ck.toggled.connect(self._update_buttons)
            box.addWidget(ck)
            self.scenario_boxes[name] = ck
        for quick in ("straight", "turns", "void"):
            self.scenario_boxes[quick].setChecked(True)

        mode = QHBoxLayout()
        self.quick_radio = QRadioButton("Quick", card)
        self.quick_radio.setChecked(True)
        self.quick_radio.setToolTip("60 frames at fps 10 / 15 m/s")
        self.full_radio = QRadioButton("Full", card)
        self.full_radio.setToolTip("150 frames at fps 10+30 and 10+20 m/s")
        for radio in (self.quick_radio, self.full_radio):
            radio.toggled.connect(self._on_mode_changed)
            mode.addWidget(radio)
        box.addLayout(mode)
        box.addStretch()
        return card

    def _budget_card(self) -> QGroupBox:
        card = QGroupBox("Scenario budget", self)
        grid = QGridLayout(card)
        self.frames_spin = QSpinBox(card)
        self.frames_spin.setRange(2, 2000)
        self.frames_spin.setValue(60)
        self.frames_spin.setToolTip(tip_for("bench.frames"))
        self.fps_spin = QSpinBox(card)
        self.fps_spin.setRange(1, 120)
        self.fps_spin.setValue(10)
        self.fps_spin.setToolTip(tip_for("bench.fps"))
        self.speed_spin = QSpinBox(card)
        self.speed_spin.setRange(1, 90)
        self.speed_spin.setValue(15)
        self.speed_spin.setToolTip(tip_for("bench.speed"))
        for row, (label, spin) in enumerate(
            (("frames", self.frames_spin), ("fps", self.fps_spin), ("speed m/s", self.speed_spin))
        ):
            grid.addWidget(QLabel(label, card), row, 0)
            grid.addWidget(spin, row, 1)
            spin.valueChanged.connect(self._update_buttons)
        return card

    def _sweep_card(self) -> QGroupBox:
        card = QGroupBox("Parameter sweep (one value per key, OAT)", self)
        box = QVBoxLayout(card)
        self.sweep_box = QVBoxLayout()
        box.addLayout(self.sweep_box)

        self.sweep_key = QComboBox(card)
        self.sweep_key.addItems(list(param_registry()))
        self.sweep_key.setToolTip(tip_for(self.sweep_key.currentText()))
        self.sweep_key.currentTextChanged.connect(
            lambda selected: self.sweep_key.setToolTip(tip_for(selected))
        )
        self.sweep_values = QLineEdit(card)
        self.sweep_values.setPlaceholderText("e.g. 0.75,0.82,0.88")
        self.sweep_values.setFixedWidth(220)
        add_btn = QPushButton("Add", card)
        add_btn.setToolTip("Add this key with its values to the sweep")
        add_btn.clicked.connect(self.add_sweep_row)

        picker = QHBoxLayout()
        picker.addWidget(QLabel("key", card))
        picker.addWidget(self.sweep_key, 1)
        picker.addWidget(QLabel("values", card))
        picker.addWidget(self.sweep_values)
        picker.addWidget(add_btn)
        picker.addStretch()
        box.addLayout(picker)

        self.sweep_list_lbl = QLabel("", card)
        self.sweep_list_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 8pt;")
        self.sweep_list_lbl.setWordWrap(True)
        box.addWidget(self.sweep_list_lbl)
        return card

    def _table(self) -> QTableWidget:
        table = QTableWidget(0, len(_COLUMNS), self)
        table.setHorizontalHeaderLabels([title for title, _key in _COLUMNS])
        table.setSortingEnabled(True)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setAlternatingRowColors(True)
        table.verticalHeader().setVisible(False)
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table = table
        return table

    def _charts(self) -> QWidget:
        """Two QtCharts views: mean latency per engine, error vs a swept key."""
        panel = QWidget(self)
        box = QVBoxLayout(panel)
        box.setContentsMargins(0, 0, 0, 0)
        self.charts_ok = charts_available()
        if not self.charts_ok:
            lbl = QLabel("PySide6.QtCharts is unavailable", panel)
            lbl.setStyleSheet(f"color: {YELLOW};")
            box.addWidget(lbl)
            return panel

        self.latency_chart = QChart()
        self.latency_series = QBarSeries()
        self.latency_sets: dict[str, QBarSet] = {}
        self.latency_chart.addSeries(self.latency_series)
        self.latency_chart.setTitle("Mean latency by engine (ms)")
        self.latency_chart.legend().setVisible(False)
        self.latency_axis_x = QBarCategoryAxis()
        self.latency_axis_x.setTitleText("engine")
        self.latency_axis_y = QValueAxis()
        self.latency_axis_y.setTitleText("ms")
        self.latency_chart.addAxis(self.latency_axis_x, Qt.AlignmentFlag.AlignBottom)
        self.latency_chart.addAxis(self.latency_axis_y, Qt.AlignmentFlag.AlignLeft)
        self.latency_series.attachAxis(self.latency_axis_x)
        self.latency_series.attachAxis(self.latency_axis_y)
        self.latency_view = QChartView(self.latency_chart, self)
        self.latency_view.setMinimumHeight(180)
        box.addWidget(self.latency_view, 1)

        self.error_chart = QChart()
        self.error_chart.setTitle("Position error vs swept value")
        self.error_axis_x = QValueAxis()
        self.error_axis_x.setTitleText("value")
        self.error_axis_y = QValueAxis()
        self.error_axis_y.setTitleText("err px")
        self.error_chart.addAxis(self.error_axis_x, Qt.AlignmentFlag.AlignBottom)
        self.error_chart.addAxis(self.error_axis_y, Qt.AlignmentFlag.AlignLeft)
        self.error_chart.legend().setVisible(False)
        self.error_series: list[QLineSeries] = []
        self.error_view = QChartView(self.error_chart, self)
        self.error_view.setMinimumHeight(180)
        box.addWidget(self.error_view, 1)
        return panel
