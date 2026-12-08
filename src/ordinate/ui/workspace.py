"""Centre of the window: every workbook, graph and note has its own window, like in Origin.

A window normally fills the whole space; the tabs switch between them. They can also be tiled or left floating."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QLabel, QMdiArea, QMdiSubWindow, QPushButton, QStackedWidget, QTabBar,
                               QToolButton, QVBoxLayout, QWidget)

from . import theme


class EmptyState(QWidget):
    """Shown when no window is open."""

    def __init__(self, on_import, on_open, on_book):
        super().__init__(objectName="empty")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        C = Qt.AlignmentFlag.AlignCenter
        lay = QVBoxLayout(self)
        lay.addStretch()
        lay.addWidget(QLabel("No window is open", objectName="headline", alignment=C))
        lay.addWidget(QLabel("Open one from the Project list, or drop a data file here.", objectName="muted", alignment=C, wordWrap=True))
        lay.addSpacing(16)
        row = QHBoxLayout()
        row.addStretch()
        for text, fn, name in (("Import data", on_import, "primary"), ("New workbook", on_book, ""), ("Open project", on_open, "")):
            b = QPushButton(text, objectName=name)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch()
        lay.addLayout(row)
        lay.addStretch()


class _Window(QMdiSubWindow):
    """Closing hides the item; it stays in the project."""
    closed = Signal(object)

    def fill(self, on: bool):
        """Fill the space without a title bar (the tab is the title), or become a floating window."""
        bare = bool(self.windowFlags() & Qt.WindowType.FramelessWindowHint)
        if bare != on:
            if bare:
                self.showNormal()
            self.setWindowFlag(Qt.WindowType.FramelessWindowHint, on)
        self.showMaximized() if on else self.showNormal()

    def retheme(self):
        p = self.palette()
        R = QPalette.ColorRole
        p.setColor(R.Highlight, QColor(theme.C["select"]))
        p.setColor(R.HighlightedText, QColor(theme.C["text"]))
        self.setPalette(p)

    def closeEvent(self, ev):
        ev.ignore()
        view = self.widget()
        QTimer.singleShot(0, self, lambda: self.closed.emit(view))


class Workspace(QWidget):
    activated = Signal(object)

    def __init__(self, empty: QWidget):
        super().__init__()
        self.current = None
        self.maximized = True
        self._subs: dict[str, _Window] = {}
        self._busy = False
        self.tabs = QTabBar(tabsClosable=True, movable=True, expanding=False, documentMode=True)
        self.tabs.setProperty("active", True)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setAcceptDrops(True)
        self.tabs.setChangeCurrentOnDrag(True)  # columns can be dragged to a graph behind another window
        self.tabs.currentChanged.connect(self._tab)
        self.tabs.tabCloseRequested.connect(lambda i: self.remove(self._view(self.tabs.tabData(i))))
        self.mdi = QMdiArea()
        self.mdi.subWindowActivated.connect(self._sub_activated)
        self.stack = QStackedWidget()
        self.stack.addWidget(empty)
        self.stack.addWidget(self.mdi)
        bar = QWidget(objectName="windowbar")
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        row = QHBoxLayout(bar)
        row.setContentsMargins(0, 0, 6, 0)
        row.setSpacing(0)
        row.addWidget(self.tabs, 1)
        self.buttons = []
        for name, tip, fn in (("single", "One window fills the space", self.maximize), ("tile", "Show all windows side by side", self.tile),
                              ("cascade", "Floating windows", self.cascade)):
            b = QToolButton(toolTip=tip)
            b.setAccessibleName(tip)
            b.setIconSize(QSize(17, 17))
            b.clicked.connect(fn)
            row.addWidget(b)
            self.buttons.append((b, name))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(bar)
        lay.addWidget(self.stack, 1)
        self.bar = bar
        QApplication.instance().focusChanged.connect(self._focus)
        self._update()

    def retheme(self):
        self.mdi.setBackground(QColor(theme.C["hover"]))
        for s in self._subs.values():
            s.retheme()
        for b, name in self.buttons:
            b.setIcon(theme.icon(name))

    def _focus(self, _, new):
        w = new
        while w is not None:
            if w in self.views():
                return self.activate(w) if w is not self.current else None
            w = w.parentWidget()

    # -- lookups ------------------------------------------------------------------
    def views(self) -> list:
        return [s.widget() for s in self._subs.values()]

    def _view(self, iid):
        return self._subs[iid].widget() if iid in self._subs else None

    def _index(self, iid) -> int:
        return next((i for i in range(self.tabs.count()) if self.tabs.tabData(i) == iid), -1)

    def _update(self):
        self.stack.setCurrentIndex(1 if self._subs else 0)
        self.bar.setVisible(bool(self._subs))

    # -- windows ------------------------------------------------------------------
    def add(self, view, title, icon_name="graph"):
        sub = _Window()
        sub.setWidget(view)
        sub.retheme()
        sub.setWindowTitle(title)
        sub.setWindowIcon(theme.icon(icon_name))
        sub.closed.connect(self.remove)
        sub.windowStateChanged.connect(lambda old, new, s=sub: self._state(s, new))
        self._busy = True
        self.mdi.addSubWindow(sub)
        sub.resize(680, 520)
        self._subs[view.item_id] = sub
        self._busy = False
        i = self.tabs.count()
        self.tabs.blockSignals(True)
        self.tabs.addTab(theme.icon(icon_name), title)
        self.tabs.setTabData(i, view.item_id)
        self.tabs.blockSignals(False)
        self._update()
        self.activate(view)

    def rename(self, view, title):
        i = self._index(view.item_id)
        if self.tabs.tabText(i) != title:
            self.tabs.setTabText(i, title)
            self._subs[view.item_id].setWindowTitle(title)

    def remove(self, view):
        if view is None or view.item_id not in self._subs:
            return
        if hasattr(view, "flush"):
            view.flush()
        if view.item_id not in self._subs:  # flushing can refresh everything
            return
        sub = self._subs.pop(view.item_id)
        was = self.current is view
        if was:
            self.current = None
        self._busy = True
        i = self._index(view.item_id)
        self.tabs.blockSignals(True)
        self.tabs.removeTab(i)
        self.tabs.blockSignals(False)
        self.mdi.removeSubWindow(sub)
        sub.hide()
        sub.deleteLater()
        self._busy = False
        self._update()
        if was:
            self.activate(self._view(self.tabs.tabData(min(i, self.tabs.count() - 1))) if self._subs else None)

    def activate(self, view):
        if self._busy:
            return
        self.current = view
        if view is not None:
            self._busy = True
            sub = self._subs[view.item_id]
            self.tabs.setCurrentIndex(self._index(view.item_id))
            self.mdi.setActiveSubWindow(sub)
            if self.maximized:
                sub.fill(True)
            elif sub.isMaximized() or sub.isMinimized() or not sub.isVisible():
                sub.fill(False)
            self._busy = False
        self.activated.emit(view)

    def _tab(self, i):
        if i >= 0 and not self._busy:
            self.activate(self._view(self.tabs.tabData(i)))

    def _sub_activated(self, sub):
        # None means the whole application lost focus, which changes nothing here.
        if sub is not None and not self._busy and sub.widget() is not None and sub.widget() is not self.current:
            self.activate(sub.widget())

    def _state(self, sub, new):
        """Follow the window's own maximize and restore buttons."""
        if self._busy or sub.widget() is not self.current or new & Qt.WindowState.WindowMinimized:
            return
        on = bool(new & Qt.WindowState.WindowMaximized)
        if on != self.maximized:
            self.maximized = on
            QTimer.singleShot(0, self, lambda: self.activate(self.current))

    # -- arrangement --------------------------------------------------------------
    def maximize(self):
        self.maximized = True
        self.activate(self.current)

    def _arrange(self, how):
        self.maximized = False
        self._busy = True
        for s in self._subs.values():
            s.fill(False)
        how()
        self._busy = False
        self.activate(self.current)

    def tile(self):
        self._arrange(self.mdi.tileSubWindows)

    def cascade(self):
        def place():
            w, h = max(420, self.mdi.width() * 3 // 5), max(320, self.mdi.height() * 2 // 3)
            for k, s in enumerate(self._subs.values()):
                s.setGeometry(24 + 32 * (k % 8), 20 + 32 * (k % 8), w, h)
        self._arrange(place)
