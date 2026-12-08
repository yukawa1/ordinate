"""Global fit: one function, several data sets, shared parameters."""
from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QPlainTextEdit, QPushButton, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..core import fitting as ft
from ..core import operations
from ..core.render import PALETTE
from .fit_dialog import CUSTOM


class GlobalDialog(QDialog):
    def __init__(self, parent, project, sets, settings=None):
        """sets: [sheet id, x id, y id, error id, label] of each curve on offer."""
        super().__init__(parent)
        self.setWindowTitle("Global fit")
        self.resize(1120, 720)
        self.sets = [list(s) for s in sets]
        self.data = [operations.curve(project, *s[:4]) for s in sets]
        self.result, self.model = None, None
        self.list = QListWidget()
        for s in self.sets:
            it = QListWidgetItem(s[4], self.list)
            it.setCheckState(Qt.CheckState.Checked)
            if settings:                  # the results have a place for each of these
                it.setFlags(Qt.ItemFlag.ItemIsEnabled)
        self.list.setMaximumHeight(130)
        self.kind = QComboBox()
        self.kind.addItems(list(ft.MODELS))
        self.kind.insertSeparator(self.kind.count())
        self.kind.addItems([f"Multiple peaks: {s}" for s in ft.SHAPES])
        self.kind.insertSeparator(self.kind.count())
        self.kind.addItem(CUSTOM)
        self.npeaks = QSpinBox(minimum=1, maximum=10, value=2)
        self.expr = QLineEdit("a*exp(-x/b) + c")
        self.lo, self.hi = QLineEdit(placeholderText="All data"), QLineEdit(placeholderText="All data")
        errors = any(d[2] is not None for d in self.data)
        self.use_err = QCheckBox("Weight by Y error columns (1/σ²)", checked=all(d[2] is not None for d in self.data), enabled=errors)
        self.abs_err = QCheckBox("Errors are absolute (do not rescale)", enabled=errors)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Parameter", "Shared", "Start", "Fixed", "Min", "Max"])
        self.table.horizontalHeader().setDefaultSectionSize(76)
        self.table.verticalHeader().hide()
        run = QPushButton("Fit", default=True)
        run.clicked.connect(self.run)
        self.form = QFormLayout()
        self.form.addRow("Function", self.kind)
        self.form.addRow("Number of peaks", self.npeaks)
        self.form.addRow("y =", self.expr)
        r = QHBoxLayout()
        r.addWidget(self.lo)
        r.addWidget(self.hi)
        self.form.addRow("X from / to", r)
        self.form.addRow("", self.use_err)
        self.form.addRow("", self.abs_err)
        left = QWidget()
        v = QVBoxLayout(left)
        v.addWidget(QLabel("Data sets"))
        v.addWidget(self.list)
        v.addLayout(self.form)
        v.addWidget(QLabel("Tick Shared for parameters that have the same value in every data set. Leave Start empty to estimate it.", objectName="muted",
                           wordWrap=True))
        v.addWidget(self.table, 1)
        v.addWidget(run)
        self.fig = Figure(facecolor="white", layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.text = QPlainTextEdit(readOnly=True)
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self.canvas)
        right.addWidget(self.text)
        right.setSizes([420, 280])
        split = QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([500, 620])
        B = QDialogButtonBox.StandardButton
        box = QDialogButtonBox(B.Ok | B.Cancel)
        self.ok = box.button(B.Ok)
        self.ok.setText("Add to project")
        self.ok.setAutoDefault(False)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(split, 1)
        lay.addWidget(box)
        if settings:
            self.expr.setText(settings.get("expr") or self.expr.text())
            self.npeaks.setValue(settings.get("npeaks") or 2)
            self.kind.setCurrentText(settings["kind"])
            for w, key in ((self.lo, "lo"), (self.hi, "hi")):
                w.setText("" if settings.get(key) is None else f"{settings[key]:.10g}")
            self.use_err.setChecked(bool(settings.get("use_err")))
            self.abs_err.setChecked(bool(settings.get("abs_err")))
        self.choose()
        if settings and self.model and len(settings["shared"]) == len(self.model.params):
            self._fill(settings["shared"], settings["start"], settings["fixed"], settings["lower"], settings["upper"])
            self.run()
        self.kind.currentTextChanged.connect(self.choose)
        self.npeaks.valueChanged.connect(self.choose)
        self.expr.editingFinished.connect(self.choose)
        for sig in (self.table.itemChanged, self.list.itemChanged, self.lo.editingFinished, self.hi.editingFinished, self.use_err.toggled,
                    self.abs_err.toggled):
            sig.connect(lambda *_: self.stale())

    def choose(self):
        k = self.kind.currentText()
        self.form.setRowVisible(self.npeaks, k.startswith("Multiple"))
        self.form.setRowVisible(self.expr, k == CUSTOM)
        old = self.model
        try:
            self.model = operations.build_model({"kind": k, "npeaks": self.npeaks.value(), "expr": self.expr.text()})
        except (ValueError, TypeError) as exc:
            self.model = None
            self.table.setRowCount(0)
            return self.stale(f"Cannot fit: {exc}")
        if old is not None and (old.name, old.expr) == (self.model.name, self.model.expr):
            return
        lo, hi = ft.default_bounds(self.model)
        n = len(self.model.params)
        finite = lambda a: [float(v) if np.isfinite(v) else None for v in a]
        self._fill([False] * n, [None] * n, [False] * n, finite(lo), finite(hi))
        self.stale()

    def _fill(self, shared, start, fixed, lower, upper):
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.model.params))
        text = lambda v: "" if v is None else f"{v:.10g}"
        for i, name in enumerate(self.model.params):
            for j, t in enumerate((name, shared[i], text(start[i]), fixed[i], text(lower[i]), text(upper[i]))):
                it = QTableWidgetItem(t if isinstance(t, str) else "")
                if j == 0:
                    it.setFlags(Qt.ItemFlag.ItemIsEnabled)
                elif j in (1, 3):
                    it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
                    it.setCheckState(Qt.CheckState.Checked if t else Qt.CheckState.Unchecked)
                self.table.setItem(i, j, it)
        self.table.blockSignals(False)

    def stale(self, text="Choose the function and the shared parameters, then press Fit."):
        self.result = None
        self.ok.setEnabled(False)
        self.text.setPlainText(text)
        self.draw()

    def on(self) -> list[int]:
        return [i for i in range(self.list.count()) if self.list.item(i).checkState() == Qt.CheckState.Checked]

    def settings(self) -> dict:
        def num(w, what):
            t = w.text().strip()
            try:
                return float(t) if t else None
            except ValueError:
                raise ValueError(f"{what}: '{t}' is not a number") from None
        R = range(self.table.rowCount())
        names = self.model.params
        ticked = lambda j: [self.table.item(i, j).checkState() == Qt.CheckState.Checked for i in R]
        column = lambda j: [num(self.table.item(i, j), names[i]) for i in R]
        p = {"sets": [self.sets[i] for i in self.on()], "kind": self.kind.currentText(), "npeaks": self.npeaks.value(), "expr": self.expr.text(),
             "shared": ticked(1), "start": column(2), "fixed": ticked(3), "lower": column(4), "upper": column(5),
             "lo": num(self.lo, "X from"), "hi": num(self.hi, "X to"), "use_err": self.use_err.isChecked(), "abs_err": self.abs_err.isChecked()}
        return p | ({"values": self.result.whole.values.tolist()} if self.result else {})

    def run(self):
        if not self.model:
            return
        self.result = None
        try:
            self.result = operations.run_global(self.settings(), [a for i in self.on() for a in self.data[i]])
        except Exception as exc:
            return self.stale(f"Cannot fit: {exc}")
        self.ok.setEnabled(True)
        self.text.setPlainText(self.result.report())
        self.draw()

    def draw(self):
        self.fig.clear()
        ax = self.fig.subplots()
        for k, i in enumerate(self.on()):
            x, y, _ = self.data[i]
            n, color = min(len(x), len(y)), PALETTE[k % len(PALETTE)]
            ax.plot(x[:n], y[:n], "o", ms=3, color=color, alpha=0.6, label=self.sets[i][4])
            if self.result:
                p = self.result.parts[k]
                g = np.linspace(p.x.min(), p.x.max(), 500)
                with np.errstate(all="ignore"):
                    ax.plot(g, p.predict(g), color=color, lw=1.8)
        if 0 < len(self.on()) <= 12:
            ax.legend(frameon=False, fontsize="small")
        self.canvas.draw_idle()
