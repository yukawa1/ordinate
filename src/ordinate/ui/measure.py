"""Tools that measure curves directly on a graph: an adjustable region and a data reader."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from ..core import fitting as ft
from ..core import region
from ..core.model import Shape
from ..core.operations import region_fit_params
from ..core.render import plot_label

ACCENT, RESULT = QColor("#2F66E0"), QColor("#D81B60")
MODES = ["Integrate", "Quick fit", "Find peaks", "Statistics"]
GRIP = 16  # height of the bar that moves the region, in screen pixels


def curve_data(project, p):
    """(sheet, x column, y column, x, y, errors), without masked points; None if the data is gone."""
    s = project.sheet(p.sheet_id)
    y = s.column(p.y_id) if s else None
    x = s.column(p.x_id) if s and p.x_id else None
    if y is None or (p.x_id and (x is None or x.is_text)):
        return None
    yv = y.usable()
    err = s.column(p.yerr_id) if p.yerr_id else None
    return s, x, y, (x.usable() if x else np.arange(1, len(yv) + 1, dtype=float)), yv, err.numbers() if err else None


class Region(QWidget):
    """Bar under the graph, and the shaded range on it."""

    def __init__(self, view):
        super().__init__(objectName="regionbar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.view, self.layer_id, self.range = view, None, (0.0, 1.0)
        self.output = None            # (kind, plot id, payload) for "Add to project"
        self.lines, self.fill, self.dots = [], None, []
        self.curve, self.mode, self.option = QComboBox(), QComboBox(), QComboBox()
        self.mode.addItems(MODES)
        for w, name in ((self.curve, "Curve"), (self.mode, "Measurement"), (self.option, "Option")):
            w.setAccessibleName(name)
            w.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            w.setMinimumContentsLength(9)
        self.text = QLabel(wordWrap=True, textInteractionFlags=Qt.TextInteractionFlag.TextSelectableByMouse)
        self.text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.keep = QPushButton("Add to project")
        self.keep.clicked.connect(self._keep)
        shut = QToolButton(text="✕", toolTip="Close the region")
        shut.setAccessibleName("Close the region")
        shut.clicked.connect(self.close_region)
        row = QHBoxLayout()
        for w in (self.mode, self.option, self.curve):
            row.addWidget(w)
        row.addStretch()
        row.addWidget(self.keep)
        row.addWidget(shut)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.addLayout(row)
        lay.addWidget(self.text)
        self.timer = QTimer(self, singleShot=True, interval=60)
        self.timer.timeout.connect(self.calculate)
        self.mode.currentTextChanged.connect(self._mode)
        self.option.currentTextChanged.connect(lambda: self.calculate())
        self.curve.currentIndexChanged.connect(lambda: self.calculate())
        self._mode()
        self.hide()

    @property
    def active(self) -> bool:
        return self.layer_id is not None

    def _mode(self):
        m = self.mode.currentText()
        self.option.blockSignals(True)
        self.option.clear()
        if m == "Quick fit":
            self.option.addItems([k for k in ft.MODELS])
            self.option.setCurrentText("Gaussian")
        elif m == "Integrate":
            self.option.addItems(region.BASELINES)
        self.option.blockSignals(False)
        self.option.setVisible(self.option.count() > 0)
        self.calculate()

    # -- life ---------------------------------------------------------------------
    def start(self, layer_id, lo, hi):
        self.layer_id, self.range = layer_id, (min(lo, hi), max(lo, hi))
        self.show()
        self.reload(True)

    def close_region(self):
        self.layer_id, self.output = None, None
        self.lines, self.fill, self.dots = [], None, []
        self.hide()
        self.view.canvas.update()

    def reload(self, pick=False):
        """The graph changed: refresh the list of curves and the result."""
        if not self.active:
            return
        la = self.view.graph.layer(self.layer_id)
        if la is None:
            return self.close_region()
        ids = [p for p in la.plots if p.id in self.view.figure.parts["points"]]
        want = self.curve.currentData()
        if pick or want not in [p.id for p in ids]:
            sel = self.view.sel
            symbols = [p for p in ids if p.kind in ("scatter", "line+symbol")]
            want = sel[1] if sel and sel[0] == "plot" and sel[1] in [p.id for p in ids] else (symbols or ids or [None])[0]
            want = getattr(want, "id", want)
        self.curve.blockSignals(True)
        self.curve.clear()
        for p in ids:
            self.curve.addItem(plot_label(p, self.view.doc.project), p.id)
        self.curve.setCurrentIndex(self.curve.findData(want))
        self.curve.blockSignals(False)
        self.calculate()

    # -- result -------------------------------------------------------------------
    def calculate(self):
        self.lines, self.fill, self.dots, self.output = [], None, [], None
        self.keep.setEnabled(False)
        if not self.active:
            return
        lo, hi = self.range
        ax = self.view._axes(self.layer_id)
        head = f"X from {self.view.value(ax, 'x', lo)} to {self.view.value(ax, 'x', hi)}.   "
        p = self.view.graph.plot(self.curve.currentData())
        data = curve_data(self.view.doc.project, p) if p else None
        try:
            if data is None:
                raise ValueError("This curve has no numeric data")
            _, _, _, x, y, err = data
            m, opt = self.mode.currentText(), self.option.currentText()
            if m == "Integrate":
                out, gx, gy, gb = region.integrate(x, y, lo, hi, opt)
                self.fill = (gx, gy, gb)
                rows = [out]
            elif m == "Statistics":
                rows = [region.statistics(x, y, lo, hi)]
            elif m == "Find peaks":
                rows = region.peaks(x, y, lo, hi)
                self.dots = [(r["Peak X"], r["Peak Y"]) for r in rows]
            else:
                r = region.fit(x, y, lo, hi, opt, err)
                g = np.linspace(r.x.min(), r.x.max(), 300)
                with np.errstate(all="ignore"):
                    self.lines = [(g, r.predict(g))]
                text = ",  ".join(f"{n} = {v:.6g} ± {e:.2g}" for n, v, e in zip(r.model.params, r.values, r.errors))
                if r.model.derived:
                    text += "".join(f",  {n} = {v:.6g}" for n, v in r.model.derived(dict(zip(r.model.params, r.values))).items())
                text += f",  R² = {r.r2:.5f}" + "".join(f"\nWarning: {w}" for w in r.warnings)
                self.output = ("Quick fit", p.id, (r, region_fit_params(r, lo, hi, err is not None)))
                rows = None
            if rows is not None:
                show = lambda r: ",  ".join(f"{k} = {v:.6g}" for k, v in r.items() if np.isfinite(v))
                text = show(rows[0]) if len(rows) == 1 else f"{len(rows)} peaks at X = " + ", ".join(f"{r['Peak X']:.6g}" for r in rows[:12])
                if m == "Find peaks" and len(rows) > 12:
                    text += " …"
                self.output = (m, p.id, {"lo": lo, "hi": hi, "option": opt, "graph": self.view.graph.name})
            self.text.setText(head + text)
            self.keep.setEnabled(True)
        except Exception as exc:  # any failed measurement is just reported
            self.text.setText(head + str(exc))
        self.view.canvas.update()

    def _keep(self):
        if self.output:
            self.view.measured.emit(self.output)

    # -- on the page --------------------------------------------------------------
    def box(self):
        """(x0, y0, x1, y1) on the canvas."""
        ax = self.view._axes(self.layer_id) if self.active else None
        if ax is None:
            return None
        a, b = sorted(ax.transData.transform([(v, ax.get_ylim()[0]) for v in self.range])[:, 0])
        if not np.isfinite([a, b]).all():
            return None
        return max(a, ax.bbox.x0), ax.bbox.y0, min(b, ax.bbox.x1), ax.bbox.y1

    def grab(self, ev):
        """Part of the region under the mouse: left edge, right edge, or the bar that moves it."""
        b = self.box()
        if b is None or b[0] >= b[2] or not b[1] <= ev.y <= b[3]:
            return None
        r = self.view.canvas.device_pixel_ratio
        for name, x in (("l", b[0]), ("r", b[2])):
            if abs(ev.x - x) <= 5 * r:
                return name
        return "m" if b[0] < ev.x < b[2] and ev.y >= b[3] - GRIP * r else None

    def drag(self, part, start, dx):
        """start is the range in canvas pixels when the drag began."""
        ax = self.view._axes(self.layer_id)
        a, b = start
        a, b = (a + dx if part in "lm" else a), (b + dx if part in "rm" else b)
        mid = (ax.bbox.y0 + ax.bbox.y1) / 2
        lo, hi = ax.transData.inverted().transform([(a, mid), (b, mid)])[:, 0]
        self.range = (float(min(lo, hi)), float(max(lo, hi)))
        if not self.timer.isActive():
            self.timer.start()
        self.view.canvas.update()

    def paint(self, p: QPainter):
        b = self.box()
        if b is None or b[0] >= b[2]:
            return
        v, ax = self.view, self.view._axes(self.layer_id)
        rect = v._qrect(b)
        tint = QColor(ACCENT)
        tint.setAlpha(28)
        p.fillRect(rect, tint)
        tint.setAlpha(110)
        p.fillRect(QRectF(rect.x(), rect.y(), rect.width(), GRIP), tint)
        p.setPen(QPen(ACCENT, 1.5))
        p.drawLine(rect.topLeft(), rect.bottomLeft())
        p.drawLine(rect.topRight(), rect.bottomRight())
        p.setPen(QPen(QColor("white"), 1.2))
        c = QPointF(rect.center().x(), rect.y() + GRIP / 2)
        for k in (-2, 0, 2):
            p.drawLine(c + QPointF(-6, k), c + QPointF(6, k))
        p.save()
        p.setClipRect(v._qrect(ax.bbox.extents))

        def poly(x, y):
            pts = ax.transData.transform(np.column_stack([x, y]))
            pts = pts[np.isfinite(pts).all(axis=1)]
            return [v._q(*np.clip(q, -1e5, 1e5)) for q in pts]
        if self.fill is not None:
            x, y, base = self.fill
            shade = QColor(RESULT)
            shade.setAlpha(60)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(shade)
            p.drawPolygon(QPolygonF(poly(x, y) + poly(x, base)[::-1]))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(RESULT, 1, Qt.PenStyle.DashLine))
            p.drawPolyline(QPolygonF(poly(x, base)))
        p.setPen(QPen(RESULT, 2))
        for x, y in self.lines:
            p.drawPolyline(QPolygonF(poly(x, y)))
        for q in poly(*zip(*self.dots)) if self.dots else []:
            p.drawEllipse(q, 6, 6)
        p.restore()


class Reader:
    """Cross-hair that jumps from data point to data point."""

    def __init__(self, view):
        self.view = view
        self.at = self.anchor = None      # (plot id, row)

    def clear(self):
        self.at = self.anchor = None
        self.view.canvas.update()

    def points(self, pid):
        return self.view.figure.parts["points"].get(pid)

    def _valid(self, at):
        d = self.points(at[0]) if at else None
        return d is not None and at[1] < len(d[1]) and np.isfinite(d[1][at[1]] + d[2][at[1]])

    def nearest(self, x, y):
        best, near = None, np.inf
        for pid, (ax, px, py) in self.view.figure.parts["points"].items():
            if not len(px):
                continue
            with np.errstate(all="ignore"):
                q = ax.transData.transform(np.column_stack([px, py])) - (x, y)
                d = np.hypot(*q.T)
            if np.isfinite(d).any():
                i = int(np.nanargmin(d))
                if d[i] < near:
                    best, near = (pid, i), d[i]
        return best, near

    def click(self, ev, shift):
        best, _ = self.nearest(ev.x, ev.y)
        if best is None:
            return
        if shift and self.at:
            self.anchor = self.anchor or self.at
        elif not shift:
            self.anchor = None
        self.at = best
        self.view.canvas.update()

    def key(self, ev) -> bool:
        if not self._valid(self.at):
            return False
        k, (pid, i) = Qt.Key, self.at
        _, x, y = self.points(pid)
        ok = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
        if ev.key() in (k.Key_Left, k.Key_Right):
            order = ok[np.argsort(x[ok], kind="stable")]
            n = int(np.flatnonzero(order == i)[0]) + (10 if ev.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1) * (1 if ev.key() == k.Key_Right else -1)
            self.at = (pid, int(order[np.clip(n, 0, len(order) - 1)]))
        elif ev.key() in (k.Key_Up, k.Key_Down):
            ids = list(self.view.figure.parts["points"])
            pid = ids[(ids.index(pid) + (1 if ev.key() == k.Key_Up else -1)) % len(ids)]
            _, px, py = self.points(pid)
            d = np.where(np.isfinite(px) & np.isfinite(py), np.abs(px - x[i]), np.inf)
            if len(d) and np.isfinite(d).any():
                self.at = (pid, int(np.argmin(d)))
        elif ev.key() in (k.Key_Return, k.Key_Enter):
            self.label()
        elif ev.key() == k.Key_M:
            self.view.toggle_mask(pid, i)
        else:
            return False
        self.view.canvas.update()
        return True

    def label(self):
        """Write the coordinates next to the point, tied to the axis values."""
        g, (pid, i) = self.view.graph, self.at
        ax, x, y = self.points(pid)
        la = next(la for la in g.layers if any(p.id == pid for p in la.plots))
        g.objects.append(Shape("text", float(x[i]), float(y[i]), float(x[i]), float(y[i]), "data", la.id,
                               f"({self.view.value(ax, 'x', x[i], 5)}, {self.view.value(ax, 'y', y[i], 5)})", round(g.font_size * .85, 1)))
        self.view.doc.commit("Label point")

    def lines(self) -> list[str]:
        pid, i = self.at
        on, x, y = self.points(pid)
        p = self.view.graph.plot(pid)
        out = [f"{plot_label(p, self.view.doc.project)}, row {i + 1}", f"x = {self.view.value(on, 'x', x[i], 8)}", f"y = {self.view.value(on, 'y', y[i], 8)}"]
        if self._valid(self.anchor):
            _, ax, ay = self.points(self.anchor[0])
            j = self.anchor[1]
            out += [f"Δx = {x[i] - ax[j]:.6g}", f"Δy = {y[i] - ay[j]:.6g}"]
        return out

    def paint(self, p: QPainter):
        if not self._valid(self.at):
            return
        v = self.view
        for which in (self.anchor, self.at):
            if not self._valid(which):
                continue
            ax, x, y = self.points(which[0])
            q = v._q(*ax.transData.transform((x[which[1]], y[which[1]])))
            if not np.isfinite([q.x(), q.y()]).all():
                return
            box = v._qrect(ax.bbox.extents)
            p.setPen(QPen(RESULT, 1, Qt.PenStyle.SolidLine if which is self.at else Qt.PenStyle.DashLine))
            p.drawLine(QPointF(q.x(), box.top()), QPointF(q.x(), box.bottom()))
            p.drawLine(QPointF(box.left(), q.y()), QPointF(box.right(), q.y()))
            p.drawEllipse(q, 5, 5)
        text = self.lines()
        fm = p.fontMetrics()
        w, h = max(map(fm.horizontalAdvance, text)) + 16, fm.height() * len(text) + 12
        x = q.x() + 12 if q.x() + 12 + w < v.canvas.width() else q.x() - 12 - w
        y = min(max(4, q.y() - h - 12), v.canvas.height() - h - 4)
        r = QRectF(x, y, w, h)
        p.setPen(QPen(QColor("#C8CDD6"), 1))
        p.setBrush(QColor(255, 255, 255, 240))
        p.drawRoundedRect(r, 6, 6)
        p.setPen(QColor("#1A2230"))
        for k, t in enumerate(text):
            p.drawText(QPointF(x + 8, y + 6 + fm.ascent() + k * fm.height()), t)
        p.setBrush(Qt.BrushStyle.NoBrush)
