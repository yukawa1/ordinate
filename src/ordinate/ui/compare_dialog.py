"""Fit many functions to the same data and choose one."""
from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QHBoxLayout, QHeaderView, QLabel, QListWidget, QListWidgetItem, QPushButton, QSplitter,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..core import compare as cp
from ..core import fitting as ft

NOTE = ("AICc weighs how well a function fits against how many parameters it needs; lower is better. "
        "The chance is among the functions compared here: if none of them is right, the best is still wrong.")


class CompareDialog(QDialog):
    def __init__(self, parent, x, y, sigma=None, absolute=False, title="", custom="", extra=()):
        """extra: (kind, number of peaks) to tick besides the usual ones."""
        super().__init__(parent)
        self.setWindowTitle(f"Compare functions: {title}" if title else "Compare functions")
        self.resize(1080, 680)
        self.x, self.y, self.sigma, self.absolute = x, y, sigma, absolute
        self.rows, self.chosen = [], None
        self.list = QListWidget()
        some = [cp.Candidate(k) for k in ft.MODELS]
        peaks = {(f"Multiple peaks: {s}", n) for s in ft.SHAPES for n in (1, 2, 3)} | set(extra)
        more = [cp.Candidate(k, n) for k, n in sorted(peaks)]
        mine = [cp.Candidate("Custom function…", expr=custom)] if custom else []
        for c in mine + some + more:
            it = QListWidgetItem(c.name, self.list)
            it.setData(Qt.ItemDataRole.UserRole, (c.kind, c.npeaks, c.expr))
            on = c in some or c in mine or (c.kind, c.npeaks) in extra
            it.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
        go = QPushButton("Compare", default=True)
        go.clicked.connect(self.run)
        left = QWidget()
        v = QVBoxLayout(left)
        v.addWidget(QLabel("Functions to compare"))
        v.addWidget(self.list, 1)
        v.addWidget(go)
        self.table = QTableWidget(0, 7, editTriggers=QTableWidget.EditTrigger.NoEditTriggers, selectionBehavior=QTableWidget.SelectionBehavior.SelectRows,
                                  selectionMode=QTableWidget.SelectionMode.SingleSelection)
        self.table.verticalHeader().hide()
        self.table.itemSelectionChanged.connect(self.draw)
        self.table.itemDoubleClicked.connect(lambda _: self.use())
        self.fig = Figure(facecolor="white", layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.tests = QLabel(objectName="muted", wordWrap=True)
        self.tests.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        low = QWidget()
        v = QVBoxLayout(low)
        v.addWidget(self.table, 1)
        v.addWidget(self.tests)
        v.addWidget(QLabel(NOTE, objectName="muted", wordWrap=True))
        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self.canvas)
        right.addWidget(low)
        right.setSizes([270, 360])
        split = QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([270, 810])
        B = QDialogButtonBox.StandardButton
        box = QDialogButtonBox(B.Ok | B.Cancel)
        self.ok = box.button(B.Ok)
        self.ok.setText("Use this function")
        self.ok.setAutoDefault(False)
        self.ok.setEnabled(False)
        copy = QPushButton("Copy table", autoDefault=False)
        copy.clicked.connect(self.copy)
        box.accepted.connect(self.use)
        box.rejected.connect(self.reject)
        h = QHBoxLayout()
        h.addWidget(copy)
        h.addWidget(box, 1)
        lay = QVBoxLayout(self)
        lay.addWidget(split, 1)
        lay.addLayout(h)
        self.run()

    def run(self):
        items = [self.list.item(i) for i in range(self.list.count())]
        todo = [cp.Candidate(*it.data(Qt.ItemDataRole.UserRole)) for it in items if it.checkState() == Qt.CheckState.Checked]
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.rows = cp.compare(todo, self.x, self.y, self.sigma, self.absolute)
        finally:
            QGuiApplication.restoreOverrideCursor()
        head, *body = cp.table(self.rows)
        self.table.clearSelection()
        self.table.setHorizontalHeaderLabels(head)
        self.table.setRowCount(len(body))
        for i, line in enumerate(body):
            for j, t in enumerate(line):
                it = QTableWidgetItem(t)
                it.setToolTip(t)
                if 0 < j < 6:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(i, j, it)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        tests = cp.f_tests(self.rows)
        self.tests.setText("\n".join(["F tests", *tests]) if tests else "")
        self.tests.setVisible(bool(tests))
        if body:
            self.table.selectRow(0)
        self.draw()

    @property
    def current(self):
        sel = self.table.selectionModel().selectedRows()
        c = self.rows[sel[0].row()] if sel and sel[0].row() < len(self.rows) else None
        return c if c is not None and c.result else None

    def draw(self):
        self.fig.clear()
        ax = self.fig.subplots()
        ax.plot(self.x, self.y, "o", ms=3, color="#0072B2")
        c = self.current
        self.ok.setEnabled(c is not None)
        if c is not None:
            g = np.linspace(c.result.x.min(), c.result.x.max(), 800)
            with np.errstate(all="ignore"):
                ax.plot(g, c.result.predict(g), color="#D55E00")
            ax.set_title(c.name, fontsize=10)
        self.canvas.draw_idle()

    def copy(self):
        lines = ["\t".join(r) for r in cp.table(self.rows)] + cp.f_tests(self.rows)
        QGuiApplication.clipboard().setText("\n".join(lines))

    def use(self):
        c = self.current
        if c is None:
            return
        self.chosen = {"kind": c.kind, "npeaks": c.npeaks, "expr": c.expr, "values": c.result.values.tolist()}
        self.accept()
