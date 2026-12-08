from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QLineEdit,
                               QPlainTextEdit, QPushButton, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from ..core import fitting as ft
from ..core.formula import FormulaError
from .compare_dialog import CompareDialog

CUSTOM = "Custom function…"


class FitDialog(QDialog):
    def __init__(self, parent, x, y, sigma=None, title="", limits=None, settings=None):
        super().__init__(parent)
        self.setWindowTitle(f"Curve fit: {title}" if title else "Curve fit")
        self.resize(1080, 680)
        n = min([len(x), len(y)] + ([len(sigma)] if sigma is not None else []))
        self.x, self.y = x[:n], y[:n]
        self.sigma = sigma[:n] if sigma is not None else None
        self.title, self.result, self.model = title, None, None

        self.kind = QComboBox()
        self.kind.addItems(list(ft.MODELS))
        self.kind.insertSeparator(self.kind.count())
        self.kind.addItems([f"Multiple peaks: {s}" for s in ft.SHAPES])
        self.kind.insertSeparator(self.kind.count())
        self.kind.addItem(CUSTOM)
        self.npeaks = QSpinBox(minimum=1, maximum=20, value=2)
        self.expr = QLineEdit("a*exp(-x/b) + c")
        ok = np.isfinite(self.x) & np.isfinite(self.y)
        lim = limits or ((self.x[ok].min(), self.x[ok].max()) if ok.any() else (0, 1))
        self.lo, self.hi = QLineEdit(f"{lim[0]:.10g}"), QLineEdit(f"{lim[1]:.10g}")
        if limits is None:
            self.lo.clear()
            self.hi.clear()
        for w in (self.lo, self.hi):
            w.setPlaceholderText("All data")
            w.editingFinished.connect(self.draw)
        self.use_err = QCheckBox("Weight by Y error column (1/σ²)", checked=sigma is not None, enabled=sigma is not None)
        self.abs_err = QCheckBox("Errors are absolute (do not rescale)", enabled=sigma is not None)
        self.robust = QComboBox()
        for key, text in ft.ROBUST.items():
            self.robust.addItem(text, key)
        self.robust.currentIndexChanged.connect(lambda: self._edited())
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Parameter", "Value", "Fixed", "Min", "Max"])
        self.table.horizontalHeader().setDefaultSectionSize(88)
        self.table.verticalHeader().hide()
        self.table.itemChanged.connect(self._edited)
        guess, run = QPushButton("Estimate start values"), QPushButton("Fit")
        guess.setAutoDefault(False)
        run.setDefault(True)
        guess.clicked.connect(self.guess)
        comp = QPushButton("Compare functions…", autoDefault=False)
        comp.clicked.connect(self.compare)
        run.clicked.connect(self.run)
        self.text = QPlainTextEdit(readOnly=True)
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)

        self.form = QFormLayout()
        self.form.addRow("Function", self.kind)
        self.form.addRow("Number of peaks", self.npeaks)
        self.form.addRow("y =", self.expr)
        r = QHBoxLayout()
        r.addWidget(self.lo)
        r.addWidget(self.hi)
        self.form.addRow("X from / to", r)
        self.form.addRow("Outliers", self.robust)
        self.form.addRow("", self.use_err)
        self.form.addRow("", self.abs_err)
        left = QWidget()
        v = QVBoxLayout(left)
        v.addLayout(self.form)
        v.addWidget(self.table, 1)
        h = QHBoxLayout()
        h.addWidget(guess)
        h.addWidget(comp)
        h.addWidget(run)
        v.addLayout(h)
        self.fig = Figure(facecolor="white", layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self.canvas)
        right.addWidget(self.text)
        right.setSizes([430, 230])
        split = QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([470, 610])
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.ok = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.ok.setText("Add to project")
        self.ok.setAutoDefault(False)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(split, 1)
        lay.addWidget(self.buttons)
        self.kind.currentTextChanged.connect(self.choose)
        self.npeaks.valueChanged.connect(self.choose)
        self.expr.editingFinished.connect(self.choose)
        self.choose()
        if settings:
            self.load(settings)

    def compare(self):
        try:
            x, y, s = self._data()
        except ValueError:
            return self._fail("X from / to must be numbers")
        if len(x) < 4:
            return self._fail("there are too few points to compare functions")
        k = self.kind.currentText()
        d = CompareDialog(self, x, y, s, self.abs_err.isChecked(), self.title, self.expr.text() if k == CUSTOM and self.model else "",
                          [(k, self.npeaks.value())] if k.startswith("Multiple") else [])
        if d.exec() and d.chosen:
            limit = lambda w: float(w.text()) if w.text().strip() else None
            self.load({**d.chosen, "lo": limit(self.lo), "hi": limit(self.hi), "use_err": self.use_err.isChecked(), "abs_err": self.abs_err.isChecked(),
                       "robust": self.robust.currentData()})

    def settings(self) -> dict:
        """The recipe of the current result, to repeat it when the data changes."""
        _, fixed, lo, hi = self._read()
        limit = lambda w: float(w.text()) if w.text().strip() else None
        finite = lambda a: [float(v) if np.isfinite(v) else None for v in a]
        return {"kind": self.kind.currentText(), "npeaks": self.npeaks.value(), "expr": self.expr.text(), "lo": limit(self.lo), "hi": limit(self.hi),
                "use_err": self.use_err.isChecked(), "abs_err": self.abs_err.isChecked(), "robust": self.robust.currentData(), "values": self.result.values.tolist(),
                "fixed": fixed.tolist(), "lower": finite(lo), "upper": finite(hi)}

    def load(self, s: dict):
        self.expr.setText(s.get("expr") or self.expr.text())
        self.npeaks.setValue(s.get("npeaks") or 2)
        self.kind.setCurrentText(s["kind"])
        for w, key in ((self.lo, "lo"), (self.hi, "hi")):
            w.setText("" if s.get(key) is None else f"{s[key]:.10g}")
        self.use_err.setChecked(bool(s.get("use_err")) and self.sigma is not None)
        self.abs_err.setChecked(bool(s.get("abs_err")))
        self.robust.setCurrentIndex(max(0, self.robust.findData(s.get("robust") or "")))
        self.table.blockSignals(True)
        for i, v in enumerate(s["values"][:self.table.rowCount()]):
            self.table.item(i, 1).setText(f"{v:.10g}")
            if s.get("fixed"):
                self.table.item(i, 2).setCheckState(Qt.CheckState.Checked if s["fixed"][i] else Qt.CheckState.Unchecked)
            for j, key in ((3, "lower"), (4, "upper")):
                if s.get(key):
                    self.table.item(i, j).setText("" if s[key][i] is None else f"{s[key][i]:g}")
        self.table.blockSignals(False)
        self._edited()
        self.run()

    def _data(self):
        ok = np.isfinite(self.x) & np.isfinite(self.y)
        for w, op in ((self.lo, np.greater_equal), (self.hi, np.less_equal)):
            if w.text().strip():
                ok &= op(self.x, float(w.text()))
        s = self.sigma[ok] if self.sigma is not None and self.use_err.isChecked() else None
        return self.x[ok], self.y[ok], s

    def choose(self):
        k = self.kind.currentText()
        self.form.setRowVisible(self.npeaks, k.startswith("Multiple"))
        self.form.setRowVisible(self.expr, k == CUSTOM)
        try:
            if k == CUSTOM:
                if self.model and self.model.name == "Custom" and self.model.expr == self.expr.text():
                    return
                self.model = ft.custom(self.expr.text())
            elif k.startswith("Multiple"):
                self.model = ft.multipeak(k.split(": ")[1], self.npeaks.value())
            else:
                self.model = ft.MODELS[k]
        except (FormulaError, ValueError, TypeError) as exc:
            self.model = None
            return self._fail(exc)
        self.guess()

    def guess(self):
        if not self.model:
            return
        try:
            x, y, _ = self._data()
            with np.errstate(all="ignore"):
                p = np.array(self.model.guess(x, y), dtype=float)
            if len(p) != len(self.model.params) or not np.all(np.isfinite(p)):
                p = np.ones(len(self.model.params))
        except Exception:
            p = np.ones(len(self.model.params))
        lo, hi = ft.default_bounds(self.model)
        self.table.blockSignals(True)
        self.table.setRowCount(len(p))
        for i, name in enumerate(self.model.params):
            cells = [name, f"{p[i]:.8g}", "", "" if np.isinf(lo[i]) else f"{lo[i]:g}", "" if np.isinf(hi[i]) else f"{hi[i]:g}"]
            for j, t in enumerate(cells):
                it = QTableWidgetItem(t)
                if j == 0:
                    it.setFlags(Qt.ItemFlag.ItemIsEnabled)
                if j == 2:
                    it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
                    it.setCheckState(Qt.CheckState.Unchecked)
                self.table.setItem(i, j, it)
        self.table.blockSignals(False)
        self._edited()

    def _edited(self, *_):
        self._stale()
        self.text.setPlainText("Dashed line: start values. Press Fit.")
        self.draw()

    def _stale(self):
        self.result = None
        self.ok.setEnabled(False)

    def _read(self):
        def num(i, j, blank):
            t = self.table.item(i, j).text().strip()
            if not t and blank is not None:
                return blank
            try:
                return float(t)
            except ValueError:
                raise ValueError(f"{self.model.params[i]}: '{t}' is not a number") from None
        R = range(self.table.rowCount())
        return (np.array([num(i, 1, None) for i in R]),
                np.array([self.table.item(i, 2).checkState() == Qt.CheckState.Checked for i in R]),
                np.array([num(i, 3, -np.inf) for i in R]), np.array([num(i, 4, np.inf) for i in R]))

    def _fail(self, exc):
        self._stale()
        self.text.setPlainText(f"Cannot fit: {exc}")

    def run(self):
        if not self.model:
            return
        try:
            x, y, s = self._data()
            p, fixed, lo, hi = self._read()
            res = ft.fit(self.model, x, y, p, fixed, lo, hi, s, self.abs_err.isChecked(), self.robust.currentData())
        except Exception as exc:
            return self._fail(exc)
        self.table.blockSignals(True)
        for i, v in enumerate(res.values):
            self.table.item(i, 1).setText(f"{v:.10g}")
        self.table.blockSignals(False)
        self.result = res
        self.ok.setEnabled(True)
        self.text.setPlainText(res.report(self.title))
        self.draw()

    def draw(self):
        self.fig.clear()
        try:
            x, y, _ = self._data()
        except ValueError:
            return self._fail("X from / to must be numbers")
        if not len(x):
            self.canvas.draw_idle()
            return self._fail("no data in this X range")
        r = self.result
        if r:
            top, bot = self.fig.subplots(2, 1, sharex=True, height_ratios=[3, 1])
            bot.plot(r.x, r.y - r.predict(r.x), "o", ms=3, color="#0072B2")
            bot.axhline(0, color="0.4", lw=0.8)
            bot.set_ylabel("Residual")
        else:
            top = self.fig.subplots()
        top.plot(self.x, self.y, "o", ms=3, color="0.8")
        top.plot(x, y, "o", ms=3.5, color="#0072B2")
        if r and r.robust is not None and (r.robust < 0.5).any():
            out = r.robust < 0.5
            top.plot(r.x[out], r.y[out], "o", ms=8, mfc="none", mec="#D55E00", label="outliers")
            top.legend(frameon=False)
        g = np.linspace(x.min(), x.max(), 800)
        try:
            with np.errstate(all="ignore"):
                if r:
                    f, (c, _) = r.predict(g), r.bands(g)
                    top.plot(g, f, color="#D55E00")
                    top.fill_between(g, f - c, f + c, color="#D55E00", alpha=0.25, lw=0)
                elif self.model:
                    top.plot(g, np.broadcast_to(self.model.func(g, *self._read()[0]), g.shape), "--", color="0.4")
        except Exception:
            pass
        self.canvas.draw_idle()
