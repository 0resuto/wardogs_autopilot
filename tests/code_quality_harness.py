"""Shared Qt application bootstrap for the split code-quality UI tests.

Each `test_*.py` module imports this harness so the whole run shares one
QApplication, whether the modules are collected together or run one at a time.
"""

import os
import sys

from PySide6.QtWidgets import QApplication

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

QT_APP = QApplication.instance() or QApplication([])
