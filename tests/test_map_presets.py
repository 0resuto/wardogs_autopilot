"""Tests for the Map tab's preset management mixin.

A real ``MapTab`` is driven against a temporary ``PresetManager`` directory and
patched dialogs, so the repository's data/presets folder is never modified.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from autopilot.common.config import AppConfig  # noqa: E402
from autopilot.ui.presets import PresetManager  # noqa: E402
from autopilot.ui.tabs import map_presets  # noqa: E402
from autopilot.ui.tabs.map_tab import MapTab  # noqa: E402

_QT_APP = QApplication.instance() or QApplication([])


def _fake_message_box() -> Any:
    return SimpleNamespace(
        StandardButton=QMessageBox.StandardButton,
        question=MagicMock(return_value=QMessageBox.StandardButton.Yes),
        information=MagicMock(),
        critical=MagicMock(),
        warning=MagicMock(),
    )


class _FakeInputDialog:
    """Stands in for QInputDialog in _ask_preset_name."""

    result: Any = QDialog.DialogCode.Accepted
    text: str = ""

    def __init__(self, parent: Any = None) -> None:
        self.parent = parent
        self.title = ""
        self.label = ""
        self.ok_text = ""
        self.cancel_text = ""
        self.initial = ""

    def setWindowTitle(self, title: str) -> None:
        self.title = title

    def setLabelText(self, label: str) -> None:
        self.label = label

    def setOkButtonText(self, text: str) -> None:
        self.ok_text = text

    def setCancelButtonText(self, text: str) -> None:
        self.cancel_text = text

    def setTextValue(self, text: str) -> None:
        self.initial = text

    def exec(self) -> Any:
        return self.result

    def textValue(self) -> str:
        return self.text


class TestMapPresets(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cfg = AppConfig()
        self.saved = 0
        self.tab = MapTab(
            None,
            self.cfg,
            save_cfg_fn=self._on_save,
            loc_thread_supplier=lambda: None,
            app_cfg=self.cfg,
        )
        self.mgr = PresetManager(self.tmp.name, subdir="data/presets/zestafona")
        self.tab.preset_mgr = self.mgr

        def factory(subdir: str = "data/presets") -> PresetManager:
            return PresetManager(self.tmp.name, subdir=subdir)

        manager_patch = patch.object(map_presets, "PresetManager", side_effect=factory)
        manager_patch.start()
        self.addCleanup(manager_patch.stop)

        self.box = _fake_message_box()
        box_patch = patch.object(map_presets, "QMessageBox", self.box)
        box_patch.start()
        self.addCleanup(box_patch.stop)

        self.dialog = _FakeInputDialog()
        dialog_patch = patch.object(map_presets, "QInputDialog", return_value=self.dialog)
        dialog_patch.start()
        self.addCleanup(dialog_patch.stop)

    def _on_save(self) -> None:
        self.saved += 1

    def test_reload_and_selection_flows(self):
        self.mgr.save_preset("alpha", [[1.0, 2.0]])
        self.mgr.save_preset("beta", [[3.0, 4.0]])
        self.cfg.navigator.last_preset = "beta"
        self.tab.route_pts = []
        self.saved = 0

        # Startup reload selects the remembered preset and loads its route when
        # no route is set (without persisting the preset again).
        self.tab.preset_reload()
        self.assertEqual(
            [self.tab.p_sel.itemText(i) for i in range(self.tab.p_sel.count())],
            ["alpha", "beta"],
        )
        self.assertEqual(self.tab.p_sel.currentText(), "beta")
        self.assertEqual(self.tab.route_pts, [[3.0, 4.0]])
        self.assertEqual(self.saved, 0)
        self.assertEqual(self.tab.cfg["navigator"]["last_preset"], "beta")

        # Unknown last preset falls back to the first entry; an existing route
        # is not replaced by the preset route.
        self.cfg.navigator.last_preset = "gone"
        self.tab.route_pts = [[9.0, 9.0]]
        self.tab.preset_reload()
        self.assertEqual(self.tab.p_sel.currentText(), "alpha")
        self.assertEqual(self.tab.route_pts, [[9.0, 9.0]])

        # User selection is ignored while reloading or for blank names, and
        # otherwise loads + persists the preset choice.
        self.saved = 0
        self.tab._preset_reloading = True
        self.tab._on_preset_selected("alpha")
        self.assertEqual(self.tab.route_pts, [[9.0, 9.0]])
        self.tab._preset_reloading = False
        self.tab._on_preset_selected("   ")
        self.assertEqual(self.saved, 0)
        self.tab._on_preset_selected("alpha")
        self.assertEqual(self.tab.route_pts, [[1.0, 2.0]])
        self.assertEqual(self.saved, 1)
        self.assertEqual(self.cfg.navigator.last_preset, "alpha")
        self.assertEqual(self.tab.cfg["navigator"]["last_preset"], "alpha")

        # A broken preset file is reported and leaves the current route alone.
        with open(self.mgr.preset_path("broken"), "w", encoding="utf-8") as fh:
            fh.write("{not json")
        self.tab.p_sel.addItem("broken")
        # Selecting the broken entry already triggers the load error once.
        self.tab.p_sel.setCurrentText("broken")
        self.box.critical.reset_mock()
        self.tab.preset_load_sel()
        self.box.critical.assert_called_once()
        title, message = self.box.critical.call_args.args[1:3]
        self.assertEqual(title, "Presets")
        self.assertIn('Failed to read preset "broken"', message)
        self.assertEqual(self.tab.route_pts, [[1.0, 2.0]])

        # Empty selection is a no-op; an empty preset directory leaves the combo empty.
        self.tab.p_sel.clear()
        self.tab.preset_load_sel()
        with (
            tempfile.TemporaryDirectory() as empty_dir,
            patch.object(
                map_presets,
                "PresetManager",
                return_value=PresetManager(empty_dir, subdir="data/presets/zestafona"),
            ),
        ):
            self.tab.preset_reload()
            self.assertEqual(self.tab.p_sel.count(), 0)
        self.assertFalse(self.tab._preset_reloading)

    def test_ask_name_save_overwrite_and_write_errors(self):
        # Cancelled name dialog returns None and records the dialog setup.
        self.dialog.result = QDialog.DialogCode.Rejected
        self.dialog.text = "ignored"
        self.assertIsNone(self.tab._ask_preset_name("Save route as", "Save", "alpha"))
        self.assertEqual(self.dialog.title, "Save route as")
        self.assertEqual(self.dialog.label, "Preset name:")
        self.assertEqual(self.dialog.ok_text, "Save")
        self.assertEqual(self.dialog.cancel_text, "Cancel")
        self.assertEqual(self.dialog.initial, "alpha")

        # Accepted blank names warn and return None; real names are trimmed.
        self.dialog.result = QDialog.DialogCode.Accepted
        self.dialog.text = "   "
        self.assertIsNone(self.tab._ask_preset_name("New route", "Create"))
        self.box.warning.assert_called_once()
        self.assertEqual(self.box.warning.call_args.args[1:3], ("New route", "Enter a preset name"))
        self.dialog.text = "  route one  "
        self.assertEqual(self.tab._ask_preset_name("New route", "Create"), "route one")

        # _save_route_to_preset writes the file, selects it and updates both
        # config views; write errors are reported and return False.
        self.tab.route_pts = [[5.0, 6.0], [7.0, 8.0]]
        self.saved = 0
        self.assertTrue(self.tab._save_route_to_preset("fresh"))
        self.assertEqual(self.mgr.load_preset("fresh"), [[5.0, 6.0], [7.0, 8.0]])
        self.assertEqual(self.tab.p_sel.currentText(), "fresh")
        self.assertEqual(self.cfg.navigator.last_preset, "fresh")
        self.assertEqual(self.tab.cfg["navigator"]["last_preset"], "fresh")
        self.assertEqual(self.saved, 1)
        with patch.object(self.tab.preset_mgr, "save_preset", side_effect=OSError("disk full")):
            self.assertFalse(self.tab._save_route_to_preset("broken"))
        self.box.critical.assert_called_once()
        self.assertIn("Failed to save preset: disk full", self.box.critical.call_args.args[2])
        self.box.critical.reset_mock()

        # preset_save(): cancelled dialog does nothing; existing other preset
        # prompts (No keeps, Yes overwrites); current preset does not prompt;
        # a new name saves silently and becomes selected.
        self.mgr.save_preset("alpha", [[0.0, 0.0]])
        self.mgr.save_preset("beta", [[0.0, 0.0]])
        self.tab.preset_reload()
        self.tab.route_pts = [[4.0, 4.0]]
        self.dialog.result = QDialog.DialogCode.Rejected
        self.tab.preset_save()
        self.assertEqual(self.mgr.load_preset("alpha"), [[0.0, 0.0]])

        self.dialog.result = QDialog.DialogCode.Accepted
        self.dialog.text = "beta"
        self.box.question.return_value = QMessageBox.StandardButton.No
        self.tab.preset_save()
        self.box.question.assert_called_once()
        self.assertEqual(self.mgr.load_preset("beta"), [[0.0, 0.0]])

        self.box.question.return_value = QMessageBox.StandardButton.Yes
        self.tab.preset_save()
        self.assertEqual(self.mgr.load_preset("beta"), [[4.0, 4.0]])

        self.box.question.reset_mock()
        self.tab.p_sel.setCurrentText("beta")
        self.tab.route_pts = [[8.0, 8.0]]
        self.tab.preset_save()
        self.box.question.assert_not_called()
        self.assertEqual(self.mgr.load_preset("beta"), [[8.0, 8.0]])

        self.dialog.text = "fresh2"
        self.tab.preset_save()
        self.box.question.assert_not_called()
        self.assertEqual(self.mgr.load_preset("fresh2"), [[8.0, 8.0]])
        self.assertEqual(self.tab.p_sel.currentText(), "fresh2")

    def test_delete_and_route_new_flows(self):
        self.mgr.save_preset("alpha", [[1.0, 1.0]])
        self.mgr.save_preset("beta", [[2.0, 2.0]])
        self.tab.preset_reload()

        # Delete: empty selection is ignored, "No" keeps the preset, "Yes"
        # deletes it and reloads the combo.
        self.tab.p_sel.clear()
        self.tab.preset_delete()
        self.box.question.assert_not_called()
        self.tab.p_sel.addItems(["alpha", "beta"])
        self.tab.p_sel.setCurrentText("alpha")
        self.box.question.return_value = QMessageBox.StandardButton.No
        self.tab.preset_delete()
        self.assertEqual(self.mgr.list_presets(), ["alpha", "beta"])
        self.box.question.return_value = QMessageBox.StandardButton.Yes
        with patch.object(self.tab, "preset_reload") as reload_mock:
            self.tab.preset_delete()
        reload_mock.assert_called_once()
        self.assertEqual(self.mgr.list_presets(), ["beta"])

        # New route: cancelled dialog, existing name, save failure (restores
        # the previous route) and success (empty route, enters edit mode).
        self.tab.preset_reload()
        self.tab.route_pts = [[3.0, 3.0]]
        self.dialog.result = QDialog.DialogCode.Rejected
        self.tab.route_new()
        self.assertEqual(self.tab.route_pts, [[3.0, 3.0]])

        self.dialog.result = QDialog.DialogCode.Accepted
        self.dialog.text = "beta"
        self.tab.route_new()
        self.box.information.assert_called_once()
        self.assertIn("already exists", self.box.information.call_args.args[2])
        self.assertEqual(self.tab.route_pts, [[3.0, 3.0]])

        self.dialog.text = "fresh"
        with (
            patch.object(self.tab, "_save_route_to_preset", return_value=False),
            patch.object(self.tab, "_set_edit_mode") as edit_mode,
        ):
            self.tab.route_new()
        self.assertEqual(self.tab.route_pts, [[3.0, 3.0]])
        edit_mode.assert_not_called()

        with patch.object(self.tab, "_set_edit_mode") as edit_mode:
            self.tab.route_new()
        self.assertEqual(self.mgr.load_preset("fresh"), [])
        self.assertEqual(self.tab.route_pts, [])
        edit_mode.assert_called_once_with(True)


if __name__ == "__main__":
    unittest.main()
