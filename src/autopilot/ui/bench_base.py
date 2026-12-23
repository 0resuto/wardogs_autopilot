"""Shared interface for the benchmark window mixins (annotations and stubs only)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtWidgets import QWidget

if TYPE_CHECKING:
    _BaseQt = QWidget
else:
    # Runtime base stays a plain object: the window itself is the only QWidget
    # in BenchWindow's MRO.
    _BaseQt = object


class BenchWindowBase(_BaseQt):
    """Attributes and cross-mixin methods shared by the benchmark window mixins."""

    map_name: str
    status_lbl: Any
    run_btn: Any
    stop_btn: Any
    export_btn: Any
    progress: Any
    engine_boxes: Any
    scenario_boxes: Any
    quick_radio: Any
    full_radio: Any
    frames_spin: Any
    fps_spin: Any
    speed_spin: Any
    sweep_box: Any
    sweep_key: Any
    sweep_values: Any
    sweep_list_lbl: Any
    table: Any
    charts_ok: bool
    latency_chart: Any
    latency_series: Any
    latency_sets: Any
    latency_axis_x: Any
    latency_axis_y: Any
    latency_view: Any
    error_chart: Any
    error_axis_x: Any
    error_axis_y: Any
    error_series: Any
    error_view: Any

    def _on_mode_changed(self, _checked: bool = False) -> None: ...
    def _update_buttons(self, *_args: object) -> None: ...
    def add_sweep_row(self) -> None: ...
    def export_results(self) -> None: ...
    def start_run(self) -> None: ...
    def stop_run(self) -> None: ...
