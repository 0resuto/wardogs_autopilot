"""Layout tests: the wrapping FlowLayout and the adaptive sidebar column."""

import unittest
from unittest.mock import patch

from PySide6.QtCore import QEvent
from PySide6.QtWidgets import (
    QApplication,
    QGroupBox,
    QLayoutItem,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from autopilot.common.config import AppConfig
from autopilot.ui.flow_layout import FlowLayout
from tests.code_quality_harness import QT_APP  # noqa: F401


def _settle(rounds: int = 4) -> None:
    """Run the Qt layout passes so a hidden or new widget gets its geometry."""
    for _ in range(rounds):
        QApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)
        QApplication.processEvents()


def _item(flow: FlowLayout, index: int) -> QLayoutItem:
    item = flow.itemAt(index)
    assert item is not None
    return item


class TestFlowLayout(unittest.TestCase):
    """The wrapping layout: rows break instead of overflowing the column."""

    def _host(
        self, widths: list[int], heights: list[int] | None = None
    ) -> tuple[QWidget, FlowLayout]:
        host = QWidget()
        flow = FlowLayout(h_spacing=6, v_spacing=6)
        flow.setContentsMargins(0, 0, 0, 0)
        host.setLayout(flow)
        for i, width in enumerate(widths):
            btn = QPushButton(f"b{i}", host)
            btn.setFixedSize(width, (heights[i] if heights else 20))
            flow.addWidget(btn)
        # A hidden widget gets no layout pass, so the probe window must be shown.
        host.show()
        self.addCleanup(host.close)
        return host, flow

    def test_items_wrap_onto_the_next_row(self):
        host, flow = self._host([100, 100, 100])

        host.resize(220, 200)
        _settle()

        rows = sorted({_item(flow, i).geometry().top() for i in range(flow.count())})
        self.assertEqual(len(rows), 2)
        for i in range(flow.count()):
            self.assertLessEqual(_item(flow, i).geometry().right(), flow.geometry().right())
        del flow

    def test_single_item_never_exceeds_the_available_width(self):
        host, flow = self._host([400])

        host.resize(120, 200)
        _settle()

        item = _item(flow, 0)
        self.assertEqual(item.sizeHint().width(), 400)
        self.assertLessEqual(item.geometry().width(), flow.geometry().width())
        del flow

    def test_minimum_height_covers_the_stacked_layout(self):
        _, flow = self._host([100, 100], [20, 30])

        # Narrowest width: every item gets its own row, and the reported minimum
        # height must be the sum of those rows, otherwise a scroll area clips it.
        expected = 20 + flow.v_spacing + 30
        self.assertEqual(flow.minimumSize().height(), expected)
        self.assertEqual(flow.heightForWidth(flow.minimumSize().width()), expected)
        del flow

    def test_size_hint_does_not_pin_the_column_to_one_row(self):
        _, flow = self._host([100, 100])

        self.assertLessEqual(flow.sizeHint().width(), flow.minimumSize().width())
        del flow

    def test_one_row_hint_hugs_the_content(self):
        host = QWidget()
        flow = FlowLayout(h_spacing=6, v_spacing=0, one_row_hint=True)
        flow.setContentsMargins(0, 0, 0, 0)
        host.setLayout(flow)
        for i in range(2):
            btn = QPushButton(f"b{i}", host)
            btn.setFixedSize(100, 20)
            flow.addWidget(btn)
        host.show()
        self.addCleanup(host.close)

        # A floating toolbar wants the one-row width; it only wraps when it has
        # to, and the narrowest width stays reachable through minimumSize().
        self.assertEqual(flow.sizeHint().width(), 206)
        self.assertEqual(flow.minimumSize().width(), 100)
        del flow

    def test_expanding_items_share_the_row(self):
        host, flow = self._host([40, 40], [20, 20])
        for i in range(flow.count()):
            widget = _item(flow, i).widget()
            assert widget is not None
            widget.setSizePolicy(
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Preferred,
            )

        host.resize(400, 60)
        _settle()

        first = _item(flow, 0).geometry()
        second = _item(flow, 1).geometry()
        self.assertEqual(first.top(), second.top())
        self.assertLessEqual(second.right(), flow.geometry().right())
        del flow


class TestSidebarAdaptiveLayout(unittest.TestCase):
    """The Capture section must fit the 330..470 px sidebar column."""

    def _app(self):
        from autopilot.ui.app import App
        from autopilot.vision.tracker import LiveLocator

        with (
            patch.object(LiveLocator, "start", lambda _self: None),
            patch.object(App, "_load_map_worker", lambda _self, _name: None),
            patch.object(App, "_save_cfg", lambda _self: None),
        ):
            app = App(AppConfig())
        app.show()
        app.side_stack.setCurrentIndex(0)
        app.resize(1100, 760)
        return app

    def _resize_sidebar(self, app, width: int) -> None:
        app.splitter.setSizes([width, max(200, app.width() - width)])
        _settle()
        app.side_stack.setCurrentIndex(0)
        _settle()

    def test_capture_column_reaches_its_minimum_width(self):
        app = self._app()
        try:
            self._resize_sidebar(app, 330)

            self.assertLessEqual(app.roi_tab.width(), 330)
            self.assertLessEqual(app.roi_tab.diagnostics_card.width(), app.roi_tab.width())
        finally:
            app.close()

    def test_previews_wrap_and_never_overflow_the_card(self):
        app = self._app()
        try:
            roi = app.roi_tab
            for width in (330, 400, 470):
                self._resize_sidebar(app, width)
                card = roi.diagnostics_card
                rects = [roi.capture_panel.geometry(), roi.speed_panel.geometry()]
                for rect in rects:
                    self.assertLessEqual(rect.right(), card.width())
                    self.assertLessEqual(rect.bottom(), card.height())
                    self.assertGreaterEqual(rect.width(), 100)
                stacked = rects[0].top() != rects[1].top()
                self.assertEqual(stacked, rects[0].right() + 6 > rects[1].right())
        finally:
            app.close()

    def test_sidebar_cards_never_exceed_the_page_width(self):
        app = self._app()
        checked = 0
        try:
            for tab in range(app.side_stack.count()):
                app.side_stack.setCurrentIndex(tab)
                for width in (330, 470):
                    self._resize_sidebar(app, width)
                    app.side_stack.setCurrentIndex(tab)
                    _settle()
                    page = app.side_stack.currentWidget()
                    for card in page.findChildren(QGroupBox):
                        if card.parentWidget() is page:
                            checked += 1
                            self.assertLessEqual(card.width(), page.width(), card.title())
            self.assertGreater(checked, 0, "no sidebar cards were measured")
        finally:
            app.close()
