"""Benchmark result export helpers for the benchmark window (PySide6).

`export_results` asks for a directory and reports the outcome through the
window's status callback; `write_export` writes `results.csv`, `report.md` and
the per-frame JSONL files; `_fmt` formats sweep values for labels.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from PySide6.QtWidgets import QFileDialog, QWidget

from .. import PROJECT_ROOT
from ..bench import FrameRecord, RunResult, config_hash, write_csv, write_jsonl, write_report
from .bench_workers import record_key
from .theme import GREEN, RED


def export_results(
    parent: QWidget,
    results: list[RunResult],
    write_fn: Callable[[str], str],
    say: Callable[[str, str], None],
) -> None:
    """Ask for a directory and write the CSV/report/per-frame files there."""
    if not results:
        return
    start = os.path.join(PROJECT_ROOT, "output")
    chosen = QFileDialog.getExistingDirectory(parent, "Export benchmark results", start)
    if not chosen:
        return
    try:
        write_fn(chosen)
    except OSError as exc:
        say("export failed: %s" % exc, RED)
        return
    say("exported to %s" % os.path.relpath(chosen, PROJECT_ROOT), GREEN)


def write_export(
    out_dir: str,
    results: list[RunResult],
    records: dict[str, list[FrameRecord]],
    meta: Callable[[], dict[str, Any]],
) -> str:
    """Write results.csv, report.md and per_frame/*.jsonl; returns the report."""
    os.makedirs(out_dir, exist_ok=True)
    write_csv(results, os.path.join(out_dir, "results.csv"))
    per_frame = os.path.join(out_dir, "per_frame")
    for result in results:
        name = "%s_%s_%s.jsonl" % (
            result.engine,
            result.scenario,
            config_hash(result.config),
        )
        write_jsonl(records.get(record_key(result), []), os.path.join(per_frame, name))
    return write_report(results, os.path.join(out_dir, "report.md"), meta())


def _fmt(value: Any) -> str:
    return "%g" % value if isinstance(value, (int, float)) else str(value)
