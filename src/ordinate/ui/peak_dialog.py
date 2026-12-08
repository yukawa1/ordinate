"""Peak Analyzer window: baseline, then peaks, then the fit. The graph is edited with the mouse."""
from __future__ import annotations

import copy

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QPushButton, QSpinBox, QSplitter, QStackedWidget, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from ..core import fitting as ft
from ..core import peaks as pk
from ..core.render import PALETTE

HELD = ["xc", "w", "H"]
STEPS = ["Baseline", "Peaks", "Fit"]
HINTS = {"anchors": "Double-click the graph to add a point. Drag to move it, right-click to remove it.",
         "peaks": "Double-click the graph to add a peak. Drag to move it, right-click to remove it.",
         "fit": "Tick a value to keep it fixed. Type to change where the fit starts."}


def _number(v):
    return f"{v:.6g}" if np.isfinite(v) else "–"


class PeakDialog(QDialog):
    def __init__(self, parent, x, y, err=None, title="", xlabel="", limits=None, settings=None):
        super().__init__(parent)
        self.setWindowTitle(f"Peak Analyzer: {title}" if title else "Peak Analyzer")
        self.resize(1120, 720)
        self.x, self.y, self.err, self.title, self.xlabel = x, y, err, title, xlabel
        self.p = copy.deepcopy(pk.DEFAULT)
        if settings:
            self.p.update(copy.deepcopy(settings))
        else:
            ok = np.isfinite(y)
            self.p["smooth"] = int(np.clip(ok.sum() // 60, 1, 25)) | 1
            if limits:
                self.p["lo"], self.p["hi"] = map(float, limits)
            self.p["use_err"] = err is not None
        self.result, self.step, self.grab, self.busy, self.problem = None, 0, None, True, ""

        self.tabs = []
        head = QHBoxLayout()
        for i, name in enumerate(STEPS):
            b = QPushButton(f"{i + 1}  {name}", checkable=True, autoDefault=False, objectName="step", focusPolicy=Qt.FocusPolicy.NoFocus)
            b.clicked.connect(lambda _, i=i: self.go(i))
            head.addWidget(b)
            self.tabs.append(b)
        self.pages = QStackedWidget()
        for page in (self._page_baseline(), self._page_peaks(), self._page_fit()):
            self.pages.addWidget(page)
        self.note = QLabel(wordWrap=True, objectName="muted")
        self.note.setMinimumHeight(48)
        self.back, self.next, cancel = (QPushButton(t, autoDefault=False) for t in ("Back", "Next", "Cancel"))
        self.next.setObjectName("primary")
        self.back.clicked.connect(lambda: self.go(self.step - 1))
        self.next.clicked.connect(lambda: self.go(self.step + 1) if self.step < 2 else self.accept())
        cancel.clicked.connect(self.reject)
        left = QWidget()
        v = QVBoxLayout(left)
        v.addLayout(head)
        v.addWidget(self.pages, 1)
        v.addWidget(self.note)
        foot = QHBoxLayout()
        foot.addWidget(cancel)
        foot.addStretch()
        foot.addWidget(self.back)
        foot.addWidget(self.next)
        v.addLayout(foot)

        self.fig = Figure(facecolor="white", layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        for ev, f in (("button_press_event", self._press), ("motion_notify_event", self._move), ("button_release_event", self._release)):
            self.canvas.mpl_connect(ev, f)
        self.out = QTableWidget(0, len(pk.COLUMNS))
        self.out.setHorizontalHeaderLabels(pk.COLUMNS)
        self.out.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.out.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self.canvas)
        right.addWidget(self.out)
        right.setSizes([500, 180])
        split = QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([380, 740])
        split.setCollapsible(0, False)
        QVBoxLayout(self).addWidget(split)
        self._load()
        self.busy = False
        self.go(2 if settings else 0)

    # -- pages ----------------------------------------------------------------------
    def _page_baseline(self):
        w = QWidget()
        f = self.bform = QFormLayout(w)
        self.method = QComboBox()
        for k, t in pk.BASELINES.items():
            self.method.addItem(t, k)
        self.smoothness = QDoubleSpinBox(minimum=1, maximum=10, singleStep=0.5, decimals=1)
        self.asym = QDoubleSpinBox(minimum=0.0001, maximum=0.5, singleStep=0.005, decimals=4)
        self.curve = QComboBox()
        self.curve.addItems(["Straight lines", "Smooth curve"])
        self.suggest = QPushButton("Suggest points", autoDefault=False)
        self.suggest.clicked.connect(self._suggest)
        self.direction = QComboBox()
        self.direction.addItem("Up", "up")
        self.direction.addItem("Down", "down")
        self.lo, self.hi = QLineEdit(placeholderText="Start"), QLineEdit(placeholderText="End")
        r = QHBoxLayout()
        r.addWidget(self.lo)
        r.addWidget(self.hi)
        f.addRow("X from / to", r)
        f.addRow("Peaks point", self.direction)
        f.addRow("Baseline", self.method)
        f.addRow("Smoothness", self.smoothness)
        f.addRow("Asymmetry", self.asym)
        f.addRow("Between points", self.curve)
        f.addRow("", self.suggest)
        self.method.currentIndexChanged.connect(self._base_changed)
        self.direction.currentIndexChanged.connect(self._base_changed)
        self.curve.currentIndexChanged.connect(self._base_changed)
        for s in (self.smoothness, self.asym):
            s.valueChanged.connect(self._base_changed)
        for e in (self.lo, self.hi):
            e.editingFinished.connect(self._base_changed)
        return w

    def _page_peaks(self):
        w = QWidget()
        f = QFormLayout(w)
        self.smooth = QSpinBox(minimum=1, maximum=501, singleStep=2, suffix=" points")
        self.prom = QDoubleSpinBox(minimum=0.1, maximum=100, decimals=1, suffix=" %")
        self.prom.setToolTip("How far a peak must stand out, as a share of the whole height")
        self.limit = QSpinBox(minimum=1, maximum=50)
        self.hidden = QCheckBox("Also look for hidden peaks (shoulders)")
        again = QPushButton("Find peaks", autoDefault=False)
        again.clicked.connect(self.find)
        clear = QPushButton("Remove all", autoDefault=False)
        clear.clicked.connect(lambda: (self.p.update(peaks=[]), self.draw()))
        f.addRow("Smoothing", self.smooth)
        f.addRow("Smallest peak", self.prom)
        f.addRow("At most", self.limit)
        f.addRow(self.hidden)
        r = QHBoxLayout()
        r.addWidget(again)
        r.addWidget(clear)
        f.addRow(r)
        self.count = QLabel()
        f.addRow(self.count)
        for s in (self.smooth, self.prom, self.limit):
            s.valueChanged.connect(self.find)
        self.hidden.toggled.connect(self.find)
        return w

    def _page_fit(self):
        w = QWidget()
        v = QVBoxLayout(w)
        f = self.fform = QFormLayout()
        self.shape = QComboBox()
        self.shape.addItems([*pk.SHAPES, pk.INTEGRATE])
        self.share = QCheckBox("Same width for all peaks")
        self.robust = QComboBox()
        for k, t in ft.ROBUST.items():
            self.robust.addItem(t, k)
        self.use_err = QCheckBox("Weight by Y error column", enabled=self.err is not None)
        self.refind = QCheckBox("Search again for peaks when the data changes")
        self.refind.setToolTip("For batch processing of files whose peaks differ. Peaks you placed by hand are then not kept.")
        f.addRow("Shape", self.shape)
        f.addRow("Outliers", self.robust)
        f.addRow(self.share)
        f.addRow(self.use_err)
        f.addRow(self.refind)
        v.addLayout(f)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Center", "FWHM", "Height"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.itemChanged.connect(self._cell)
        v.addWidget(self.table, 1)
        for c in (self.shape, self.robust):
            c.currentIndexChanged.connect(self._fit_changed)
        for c in (self.share, self.use_err):
            c.toggled.connect(self._fit_changed)
        return w

    def _load(self):
        p, b = self.p, self.p["base"]
        self.method.setCurrentIndex(self.method.findData(b["method"]))
        self.smoothness.setValue(b["smoothness"])
        self.asym.setValue(b["asymmetry"])
        self.curve.setCurrentText(b["curve"])
        self.direction.setCurrentIndex(self.direction.findData(p["direction"]))
        for w, k in ((self.lo, "lo"), (self.hi, "hi")):
            w.setText("" if p[k] is None else f"{p[k]:.10g}")
        self.smooth.setValue(p["smooth"])
        self.prom.setValue(p["prominence"])
        self.limit.setValue(p["limit"])
        self.hidden.setChecked(p["hidden"])
        self.shape.setCurrentText(p["shape"])
        self.share.setChecked(p["share"])
        self.robust.setCurrentIndex(max(0, self.robust.findData(p["robust"])))
        self.use_err.setChecked(p["use_err"] and self.err is not None)
        self.refind.setChecked(p["refind"])

    def _read(self):
        p = self.p
        for w, k in ((self.lo, "lo"), (self.hi, "hi")):
            t = w.text().strip()
            try:
                p[k] = float(t) if t else None
            except ValueError:
                raise ValueError("X from / to must be numbers") from None
        p["base"].update(method=self.method.currentData(), smoothness=self.smoothness.value(), asymmetry=self.asym.value(),
                         curve=self.curve.currentText())
        p.update(direction=self.direction.currentData(), smooth=self.smooth.value(), prominence=self.prom.value(), limit=self.limit.value(),
                 hidden=self.hidden.isChecked(), shape=self.shape.currentText(), share=self.share.isChecked(),
                 robust=self.robust.currentData(), use_err=self.use_err.isChecked(), refind=self.refind.isChecked())

    def settings(self) -> dict:
        self._read()
        return copy.deepcopy(self.p)

    # -- steps ----------------------------------------------------------------------
    def go(self, i):
        self.step = i
        for k, b in enumerate(self.tabs):
            b.setChecked(k == i)
        self.pages.setCurrentIndex(i)
        self.back.setEnabled(i > 0)
        self.next.setText("Add to project" if i == 2 else "Next")
        self.out.setVisible(i == 2)
        if i == 0:
            self._base_changed()
        elif i == 1:
            self.draw() if self.p["peaks"] else self.find()
        else:
            if not self.p["peaks"]:
                self._search()
            self.run()

    def _base_changed(self, *_):
        if self.busy:
            return
        m = self.method.currentData()
        for w, on in ((self.smoothness, m == "als"), (self.asym, m == "als"), (self.curve, m == "anchors"), (self.suggest, m == "anchors")):
            self.bform.setRowVisible(w, on)
        if m == "anchors" and not self.p["base"]["anchors"]:
            return self._suggest()
        self.draw()

    def _suggest(self):
        try:
            self._read()
            x, y, _ = pk.prepare(self.p, self.x, self.y)
            self.p["base"]["anchors"] = pk.suggest_anchors(x, y, self.p["direction"])
        except ValueError:
            pass  # draw() shows it
        self.draw()

    def _search(self):
        try:
            self._read()
            x, y, _ = pk.prepare(self.p, self.x, self.y)
            self.p["peaks"] = pk.find(self.p, x, y - pk.baseline(self.p, x, y))
        except (ValueError, np.linalg.LinAlgError):
            self.p["peaks"] = []

    def find(self, *_):
        if not self.busy:
            self._search()
            self.draw()

    def _fit_changed(self, *_):
        if not self.busy:
            self.run()

    def run(self):
        self.result, self.problem = None, ""
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self._read()
            if not self.p["peaks"]:
                raise ValueError("No peaks yet. Add some in step 2.")
            # Here the peaks on screen count, not a new search.
            self.result = pk.analyze({**self.p, "refind": False}, self.x, self.y, self.err)
            self.p["peaks"] = self.result.starts
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            self.problem = str(exc) or type(exc).__name__
        finally:
            QApplication.restoreOverrideCursor()
        self._tables()
        self.draw()

    def _tables(self):
        fit = self.p["shape"] != pk.INTEGRATE
        self.table.setVisible(fit)
        for w in (self.share, self.robust, self.use_err):
            self.fform.setRowVisible(w, fit)
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.p["peaks"]))
        for i, q in enumerate(self.p["peaks"]):
            for j, k in enumerate(HELD):
                it = QTableWidgetItem(_number(q[k]) if k in q else "")
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                it.setCheckState(Qt.CheckState.Checked if k in q.get("hold", []) else Qt.CheckState.Unchecked)
                self.table.setItem(i, j, it)
        self.table.blockSignals(False)
        rows = self.result.rows if self.result else []
        self.out.setRowCount(len(rows))
        for i, r in enumerate(rows):
            for j, k in enumerate(pk.COLUMNS):
                self.out.setItem(i, j, QTableWidgetItem(_number(r[k])))

    def _cell(self, it):
        q, k = dict(self.p["peaks"][it.row()]), HELD[it.column()]
        hold = [h for h in q.get("hold", []) if h != k] + ([k] if it.checkState() == Qt.CheckState.Checked else [])
        try:
            v = float(it.text())
            if k == "w" and not v > 0 or not np.isfinite(v):
                raise ValueError
        except ValueError:
            return self._tables()
        if it.text() != _number(q[k]):  # typed, not only ticked
            q[k] = v
            if k == "w":  # the parts of a Voigt width follow
                q.pop("wG", None)
                q.pop("wL", None)
        q["hold"] = hold
        peaks = list(self.p["peaks"])
        peaks[it.row()] = q
        self.p["peaks"] = peaks
        self.run()

    # -- graph ----------------------------------------------------------------------
    def draw(self):
        self.fig.clear()
        self.ax = None
        p = self.p
        try:
            self._read()
            x, y, _ = pk.prepare(p, self.x, self.y)
            b = pk.baseline(p, x, y)
        except (ValueError, np.linalg.LinAlgError) as exc:
            self.note.setText(str(exc))
            self.next.setEnabled(False)
            return self.canvas.draw_idle()
        self.data = x, y - b
        dots = dict(marker="o", ms=3, lw=0, color="0.55") if len(x) < 400 else dict(lw=1, color="0.45")
        note = ""
        if self.step == 0:
            ax = self.fig.subplots()
            ok = np.isfinite(self.x[:len(self.y)]) & np.isfinite(self.y[:len(self.x)])
            n = len(ok)
            ax.plot(self.x[:n][ok], self.y[:n][ok], **{**dots, "color": "0.85"})
            ax.plot(x, y, **dots)
            m = p["base"]["method"]
            if m != "none":
                ax.plot(x, b, color=PALETTE[1], lw=1.8)
            if m == "anchors":
                note = HINTS["anchors"]
                if p["base"]["anchors"]:
                    ax.plot(*np.transpose(p["base"]["anchors"]), "o", color=PALETTE[1], ms=9, mec="white")
        elif self.step == 1:
            note = HINTS["peaks"]
            ax = self.fig.subplots()
            d = y - b
            ax.plot(x, d, **dots)
            ax.axhline(0, color="0.7", lw=0.8)
            for q in p["peaks"]:
                ax.axvline(q["xc"], color=PALETTE[0], lw=1, alpha=0.6)
                ax.plot([q["xc"]], [np.interp(q["xc"], x, d)], "o", color=PALETTE[0], ms=9, mec="white")
            n = len(p["peaks"])
            self.count.setText("No peaks found" if not n else "1 peak" if n == 1 else f"{n} peaks")
        else:
            r = self.result
            note = self.problem or (HINTS["fit"] if p["shape"] != pk.INTEGRATE else "Areas are split at the lowest point between peaks.")
            if r and r.fit:
                ax, low = self.fig.subplots(2, 1, sharex=True, height_ratios=[4, 1])
                low.plot(r.x, r.y - r.fitted, **dots)
                low.axhline(0, color="0.4", lw=0.8)
                low.set_ylabel("Residual")
                note = f"R² = {r.fit.r2:.5f}. " + "".join(f"Warning: {w}. " for w in r.fit.warnings) + note
                if r.fit.robust is not None:
                    out = r.fit.robust < 0.5
                    fy = np.interp(r.fit.x[out], r.x, r.y) if r.fit.sigma is not None else r.y[out]
                    ax.plot(r.fit.x[out], fy, "o", ms=8, mfc="none", mec=PALETTE[1])
                    note = f"{int(out.sum())} outliers circled. " + note
            else:
                ax = self.fig.subplots()
            ax.plot(x, y, **dots)
            if r:
                ax.plot(r.grid, r.grid_base, color="0.3", lw=1, ls="--")
                for i, c in enumerate(r.curves):
                    color = PALETTE[(i + 1) % len(PALETTE)]
                    ax.fill_between(r.grid, r.grid_base, c, color=color, alpha=0.3, lw=0)
                    ax.annotate(str(i + 1), (r.rows[i]["Center"], c[int(np.argmax(np.abs(c - r.grid_base)))]), color=color, weight="bold",
                                textcoords="offset points", xytext=(0, 6 if p["direction"] == "up" else -14), ha="center")
                if r.fit:
                    ax.plot(r.grid, r.total, color=PALETTE[0], lw=1.6)
        self.ax = ax
        self.fig.axes[-1].set_xlabel(self.xlabel)
        self.note.setText(note)
        self.next.setEnabled(self.step < 2 or self.result is not None)
        self.canvas.draw_idle()

    def _points(self) -> list:
        """What the mouse can grab in this step, as [x, y]."""
        if self.step == 0 and self.p["base"]["method"] == "anchors":
            return self.p["base"]["anchors"]
        if self.step == 1:
            return [[q["xc"], float(np.interp(q["xc"], *self.data))] for q in self.p["peaks"]]
        return []

    def _hit(self, ev):
        best = None
        for i, pt in enumerate(self._points()):
            px, py = self.ax.transData.transform(pt)
            d = abs(px - ev.x) if self.step == 1 else np.hypot(px - ev.x, py - ev.y)
            if d < 9 * self.canvas.device_pixel_ratio and (best is None or d < best[0]):
                best = d, i
        return best[1] if best else None

    def _press(self, ev):
        if self.ax is None or ev.inaxes is not self.ax or (self.step == 0 and self.p["base"]["method"] != "anchors") or self.step == 2:
            return
        i = self._hit(ev)
        items = self.p["base"]["anchors"] if self.step == 0 else self.p["peaks"]
        if ev.button == 3 and i is not None:
            items = items[:i] + items[i + 1:]
        elif ev.button == 1 and ev.dblclick and i is None:
            if self.step == 0:
                items = [*items, [float(ev.xdata), float(ev.ydata)]]
            else:
                x, d = self.data
                items = sorted([*items, pk.start_at(self.p, x, d, float(np.clip(ev.xdata, x[0], x[-1])))], key=lambda q: q["xc"])
        elif ev.button == 1 and i is not None and not ev.dblclick:
            self.grab = i
            return
        else:
            return
        self._put(items)

    def _put(self, items):
        if self.step == 0:
            self.p["base"]["anchors"] = items
        else:
            self.p["peaks"] = items
        self.draw()

    def _move(self, ev):
        if self.grab is None or self.ax is None or ev.inaxes is not self.ax:
            return
        i, lim = self.grab, (self.ax.get_xlim(), self.ax.get_ylim())
        if self.step == 0:
            items = list(self.p["base"]["anchors"])
            items[i] = [float(ev.xdata), float(ev.ydata)]
        else:
            x, d = self.data
            items = list(self.p["peaks"])
            old = items[i]
            items[i] = pk.start_at(self.p, x, d, float(np.clip(ev.xdata, x[0], x[-1]))) | ({"hold": old["hold"]} if old.get("hold") else {})
        self._put(items)
        if self.ax is not None:  # the view stays still under the mouse
            self.ax.set(xlim=lim[0], ylim=lim[1])

    def _release(self, ev):
        if self.grab is not None:
            self.grab = None
            self._put(sorted(self.p["peaks"], key=lambda q: q["xc"]) if self.step == 1 else self.p["base"]["anchors"])
