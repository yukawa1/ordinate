"""A graph window. Everything on the page can be clicked, dragged, double-clicked to edit, or right-clicked.

A selection is a (kind, id) pair: ("object", shape id), ("plot", plot id), or one of legend, title, xlabel, ylabel,
x, y and layer with the layer's id. Positions here are canvas pixels with y upwards, as in matplotlib."""
from __future__ import annotations

import copy
import io
import json

import matplotlib as mpl

mpl.use("QtAgg")
import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QCursor, QGuiApplication, QImage, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QMenu, QPlainTextEdit, QToolButton, QVBoxLayout, QWidget

from ..core import dates
from ..core.model import Shape, new_id
from ..core.render import KINDS, POLAR, export, plots_for, render, shape_points, shape_transform
from .dialogs import SIMPLE_KINDS, LayerContents
from .measure import Reader, Region
from .workbook_view import COLUMNS_MIME
from .theme import icon

ATTACH = [("Page", "page"), ("Layer", "layer"), ("Axis values", "data")]
REFS = ("hline", "vline")
DRAW = ("arrow", "segment", "rect", "ellipse")
CORNERS = ("nw", "ne", "sw", "se")
SIDES = ("n", "s", "e", "w")


class Toolbar(NavigationToolbar2QT):
    toolitems = [t for t in NavigationToolbar2QT.toolitems if t[0] in ("Pan", "Zoom")]


class Canvas(FigureCanvasQTAgg):
    def __init__(self, figure, view):
        super().__init__(figure)
        self.view = view

    def paintEvent(self, ev):
        super().paintEvent(ev)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.view.paint_overlay(p)
        p.end()

    def keyPressEvent(self, ev):
        if self.view.key_pressed(ev):
            ev.accept()
        else:
            super().keyPressEvent(ev)


class Page(QWidget):
    """Keeps the canvas in the proportions of the exported page, so both look the same."""

    def __init__(self, view):
        super().__init__(objectName="page")
        self.view = view
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setMinimumSize(160, 120)
        view.canvas.setParent(self)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, ev):
        if ev.mimeData().hasFormat(COLUMNS_MIME):
            ev.acceptProposedAction()

    def dragMoveEvent(self, ev):
        if ev.mimeData().hasFormat(COLUMNS_MIME):
            ev.acceptProposedAction()
            self.view.aim(self._at(ev))

    def dragLeaveEvent(self, ev):
        self.view.aim(None)

    def dropEvent(self, ev):
        if ev.mimeData().hasFormat(COLUMNS_MIME):
            ev.acceptProposedAction()
            self.view.aim(None)
            data, at = json.loads(bytes(ev.mimeData().data(COLUMNS_MIME))), self._at(ev)
            QTimer.singleShot(0, self, lambda: self.view.drop_columns(data["sheet"], data["columns"], at))

    def _at(self, ev):
        c, q = self.view.canvas, ev.position()
        r = c.device_pixel_ratio
        return (q.x() - c.x()) * r, (c.height() - (q.y() - c.y())) * r

    def resizeEvent(self, ev):
        self.fit()

    def fit(self):
        g, c, f = self.view.graph, self.view.canvas, self.view.figure
        if g is None:
            return
        m = 14
        s = max(0.1, min((self.width() - 2 * m) / g.width, (self.height() - 2 * m) / g.height))  # screen pixels per inch
        w, h = max(40, round(g.width * s)), max(40, round(g.height * s))
        f._original_dpi = w / g.width
        f._set_dpi(f._original_dpi * c.device_pixel_ratio, forward=False)
        f.set_size_inches(g.width, g.height, forward=False)
        c.setGeometry((self.width() - w) // 2, (self.height() - h) // 2, w, h)
        c.draw_idle()


class TextEditor(QPlainTextEdit):
    """Types directly on the page. Enter finishes, Shift+Enter starts a new line, Escape cancels."""

    def __init__(self, canvas, text, rect: QRectF, size: float, done):
        super().__init__(text, canvas)
        self._done = done
        f = self.font()
        f.setPixelSize(max(11, round(size)))
        self.setFont(f)
        self.setStyleSheet("background:white; color:black; border:1px solid #2F66E0; border-radius:3px; padding:0;"
                           "selection-background-color:#CFE0FF; selection-color:black;")
        self.setPlaceholderText("Type text")
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        w = max(150, round(rect.width()) + 40)
        h = max(self.fontMetrics().height() * (text.count("\n") + 1) + 16, 34)
        x = min(max(0, round(rect.x())), max(0, canvas.width() - w))
        y = min(max(0, round(rect.y())), max(0, canvas.height() - h))
        self.setGeometry(x, y, w, h)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.document().contentsChanged.connect(self._grow)
        self._grow()
        self.selectAll()
        self.show()
        self.setFocus()

    def _grow(self):
        w = max(self.fontMetrics().horizontalAdvance(ln) for ln in self.toPlainText().split("\n")) + 40
        h = self.fontMetrics().height() * self.blockCount() + 16
        self.resize(max(self.width(), min(w, self.parentWidget().width())), max(self.height(), h))

    def finish(self, keep=True):
        done, self._done = self._done, None
        if done:
            text = self.toPlainText()
            self.hide()
            self.deleteLater()
            if keep:
                done(text)

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key.Key_Escape:
            self.finish(False)
            self.parentWidget().setFocus()
        elif ev.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not ev.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.finish()
            self.parentWidget().setFocus()
        else:
            super().keyPressEvent(ev)

    def focusOutEvent(self, ev):
        super().focusOutEvent(ev)
        if ev.reason() not in (Qt.FocusReason.PopupFocusReason, Qt.FocusReason.ActiveWindowFocusReason):
            self.finish()


class GraphView(QWidget):
    readout = Signal(str)
    selected = Signal(object)        # a (kind, id) pair or None
    properties = Signal(object)      # show the settings of this
    open_sheet = Signal(str)
    export_requested = Signal()
    measured = Signal(object)        # (kind, plot id, result) to add to the project

    def __init__(self, doc, graph_id):
        super().__init__()
        self.doc, self.item_id = doc, graph_id
        self.sel = None
        self.tool = "select"
        self.editor = None
        self._drag = None
        self._aim = None             # layer under columns being dragged
        self.figure = Figure(facecolor="white")
        self.canvas = Canvas(self.figure, self)
        self.toolbar = Toolbar(self.canvas, self, coordinates=False)
        self.toolbar.hide()  # only its pan and zoom logic is used
        self.canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        bar = QWidget(objectName="graphbar")
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        row = QHBoxLayout(bar)
        row.setContentsMargins(8, 4, 8, 4)
        row.setSpacing(2)
        self.buttons = {}
        T = lambda name: lambda: self.set_tool(name)
        self.tools = ("select", "pan", "zoom", "region", "reader", "mask", "text", *DRAW)
        for name, tip, fn in (("select", "Select and move", T("select")), ("pan", "Pan: drag to move the data", T("pan")),
                              ("zoom", "Zoom: drag a box", T("zoom")), ("rescale", "Show all data", self.rescale), ("", "", None),
                              ("region", "Measure a region: drag across part of a curve", T("region")),
                              ("reader", "Read data: click a point, then use the arrow keys", T("reader")),
                              ("mask", "Mask bad points: click or drag a box (Shift to unmask)", T("mask")), ("", "", None),
                              ("text", "Text: click where you want it", T("text")), ("arrow", "Arrow: drag to draw", T("arrow")),
                              ("segment", "Line: drag to draw", T("segment")), ("rect", "Rectangle: drag to draw", T("rect")),
                              ("ellipse", "Ellipse: drag to draw", T("ellipse")), ("", "", None),
                              ("layers", "Layer contents: choose the curves", self.layer_contents), (None, "", None),
                              ("copy", "Copy image", self.copy), ("export", "Export graph", self.export_requested.emit)):
            if name is None:
                row.addStretch()
                continue
            if not name:
                row.addSpacing(12)
                continue
            b = QToolButton(toolTip=tip, checkable=name in self.tools)
            b.setAccessibleName(tip)
            b.setIconSize(QSize(18, 18))
            b.clicked.connect(lambda _=False, fn=fn: fn())
            row.addWidget(b)
            self.buttons[name] = b
        self.page = Page(self)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(bar)
        lay.addWidget(self.page, 1)
        self.region, self.reader = Region(self), Reader(self)
        lay.addWidget(self.region)
        self.retheme()
        self.axes, self._limits = [], []
        self._page_size = None
        self.canvas.mpl_connect("button_release_event", self._released)
        self.canvas.mpl_connect("button_press_event", self._pressed)
        self.canvas.mpl_connect("motion_notify_event", self._moved)
        self.set_tool("select")
        self.refresh()

    def retheme(self):
        for name, b in self.buttons.items():
            b.setIcon(icon(name))

    @property
    def graph(self):
        return self.doc.project.item(self.item_id)

    def set_tool(self, name):
        for mode in ("pan", "zoom"):  # these two toggle
            if (self.toolbar.mode.name.lower() == mode) != (name == mode):
                getattr(self.toolbar, mode)()
        if name != "reader" and self.reader.at:
            self.reader.clear()
        self.tool = name
        for n in self.tools:
            self.buttons[n].setChecked(n == name)
        if name not in ("pan", "zoom"):
            self.canvas.setCursor({"select": Qt.CursorShape.ArrowCursor, "text": Qt.CursorShape.IBeamCursor}.get(name, Qt.CursorShape.CrossCursor))

    # -- drawing ------------------------------------------------------------------
    def refresh(self):
        self._drag = None
        g = self.graph
        if (g.width, g.height) != self._page_size:
            self._page_size = (g.width, g.height)
            self.page.fit()
        try:
            self.axes = render(g, self.doc.project, self.figure)
            self.canvas.draw()
        except Exception as exc:  # bad data must not take the window down
            self.figure.clear()
            self.figure.parts = {"legends": {}, "shapes": {}, "points": {}}
            self.figure.text(0.5, 0.5, f"This graph cannot be drawn:\n{exc}", ha="center", va="center", wrap=True)
            self.axes = []
            self.canvas.draw()
        if self.sel and not self._exists(self.sel):
            self.sel = None
        self._limits = self._now()
        self.toolbar.update()
        self.region.reload()

    def _exists(self, key):
        g = self.graph
        return {"object": g.shape, "plot": g.plot}.get(key[0], g.layer)(key[1]) is not None

    def _axes(self, lid):
        return next((a for a, la in zip(self.axes, self.graph.layers) if la.id == lid), None)

    def _artists(self, key) -> list:
        kind, i = key
        if kind == "object":
            a = self.figure.parts["shapes"].get(i)
            return [a] if a is not None else []
        if kind == "legend":
            return [self.figure.parts["legends"][i][0]] if i in self.figure.parts["legends"] else []
        if kind == "plot":
            return [a for ax in self.axes for a in ax.get_children() if a.get_gid() == i]
        ax = self._axes(i)
        if ax is None:
            return []
        if kind == "layer":
            return [self._axes(la.id) for la in self.graph.mates(self.graph.layer(i))]
        if kind in ("title", "xlabel", "ylabel"):
            a = {"title": ax.title, "xlabel": ax.xaxis.label, "ylabel": ax.yaxis.label}[kind]
            return [a] if a.get_text() else []
        return []

    def _box(self, key):
        """(x0, y0, x1, y1) on the canvas, or None."""
        kind, i = key
        r = self.canvas.get_renderer()
        try:
            if kind in ("x", "y"):
                b = getattr(self._axes(i), f"{kind}axis").get_tightbbox(r)
            elif kind == "layer":
                b = self._axes(i).bbox
            else:
                arts = [a for a in self._artists(key) if a.get_visible()]
                if not arts or kind == "plot":
                    return None
                b = arts[0].get_window_extent(r)
        except (AttributeError, ValueError, RuntimeError):
            return None
        if b is None or not np.isfinite(b.extents).all():
            return None
        return tuple(b.extents)

    def _shape(self):
        return self.graph.shape(self.sel[1]) if self.sel and self.sel[0] == "object" else None

    def _ends(self, o):
        return shape_transform(o, self.graph, self.axes, self.figure).transform(shape_points(o))

    def handles(self) -> dict:
        """Resize handles of the selection: name -> canvas position."""
        if not self.sel or not self.axes:
            return {}
        o = self._shape()
        if o is not None and o.kind in REFS:
            return {}
        if o is not None and o.kind in ("arrow", "line"):
            a, b = self._ends(o)
            return {"p1": tuple(a), "p2": tuple(b)} if o.visible else {}
        if self.sel[0] not in ("object", "legend", "layer"):
            return {}
        box = self._box(self.sel)
        if box is None:
            return {}
        x0, y0, x1, y1 = box
        out = {"nw": (x0, y1), "ne": (x1, y1), "sw": (x0, y0), "se": (x1, y0)}
        if self.sel[0] == "layer" or (o is not None and o.kind != "text"):
            out |= {"n": ((x0 + x1) / 2, y1), "s": ((x0 + x1) / 2, y0), "w": (x0, (y0 + y1) / 2), "e": (x1, (y0 + y1) / 2)}
        return out

    def _q(self, x, y) -> QPointF:
        r = self.canvas.device_pixel_ratio
        return QPointF(x / r, self.canvas.height() - y / r)

    def _qrect(self, box) -> QRectF:
        return QRectF(self._q(box[0], box[3]), self._q(box[2], box[1]))

    def paint_overlay(self, p: QPainter):
        if not self.axes or self.graph is None:
            return
        accent = QColor("#2F66E0")
        dash = QPen(accent, 1, Qt.PenStyle.DashLine)
        self.region.paint(p)
        self.reader.paint(p)
        if self._aim is not None and self._axes(self._aim) is not None:
            tint = QColor(accent)
            tint.setAlpha(40)
            p.fillRect(self._qrect(self._axes(self._aim).bbox.extents), tint)
        d = self._drag
        if d and d["moving"] and d["what"] in ("region", "turn"):
            return
        if d and d["moving"]:
            dx, dy = d["delta"]
            if d["what"] == "move":
                r = self.canvas.device_pixel_ratio
                p.drawImage(QPointF(dx / r, -dy / r), d["ghost"])
                return
            p.setPen(dash)
            if d["what"] == "draw":
                a, b = d["start"], (d["start"][0] + dx, d["start"][1] + dy)
            elif d["handle"] in ("p1", "p2"):
                a, b = self._moved_ends(d)
            else:
                p.drawRect(self._qrect(self._resized(d)))
                return
            if d["what"] == "draw" and self.tool in ("rect", "ellipse", "mask", "region"):
                r = self._qrect((min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])))
                p.drawEllipse(r) if self.tool == "ellipse" else p.drawRect(r)
            else:
                p.drawLine(self._q(*a), self._q(*b))
            return
        if not self.sel:
            return
        hs = self.handles()
        box = self._box(self.sel)
        p.setPen(dash)
        if box and "p1" not in hs:
            p.drawRect(self._qrect(box).adjusted(-2, -2, 2, 2))
        p.setPen(QPen(accent, 1.2))
        p.setBrush(QColor("white"))
        for x, y in hs.values():
            q = self._q(x, y)
            p.drawRect(QRectF(q.x() - 3.5, q.y() - 3.5, 7, 7))
        if self.sel[0] == "plot":  # mark a few points along the curve
            for a in self._artists(self.sel)[:1]:
                if hasattr(a, "get_xydata") and a.axes is not None:
                    xy = np.asarray(a.get_xydata(), float)
                    xy = xy[np.isfinite(xy).all(axis=1)]
                    if len(xy):
                        pts = a.get_transform().transform(xy[np.linspace(0, len(xy) - 1, min(len(xy), 9)).astype(int)])
                        for x, y in pts:
                            if np.isfinite([x, y]).all() and a.axes.bbox.contains(x, y):
                                q = self._q(x, y)
                                p.drawRect(QRectF(q.x() - 2.5, q.y() - 2.5, 5, 5))

    # -- selecting ----------------------------------------------------------------
    def select(self, key):
        if key != self.sel:
            self.sel = key
            self.canvas.update()
            self.selected.emit(key)

    def hit(self, ev):
        """What is under the mouse, topmost first."""
        if not self.axes:
            return None
        pad = 5 * self.canvas.device_pixel_ratio
        inside = lambda b, m=0.0: b is not None and b[0] - m <= ev.x <= b[2] + m and b[1] - m <= ev.y <= b[3] + m
        layers = list(zip(self.graph.layers, self.axes))
        for o in reversed(self.graph.objects):
            art = self.figure.parts["shapes"].get(o.id)
            if art is None or not art.get_visible():
                continue
            if o.kind in ("arrow", "line", *REFS):
                a, b = self._ends(o)
                d = b - a
                t = np.clip(np.dot((ev.x, ev.y) - a, d) / max(np.dot(d, d), 1e-9), 0, 1)
                if np.hypot(*(a + t * d - (ev.x, ev.y))) <= pad + 2:
                    return "object", o.id
            elif inside(self._box(("object", o.id)), pad if o.kind != "text" else 2):
                b = self._box(("object", o.id))
                # An unfilled shape is only grabbed by its outline, so the curve inside stays clickable.
                if o.kind == "text" or o.filled or self.sel == ("object", o.id):
                    return "object", o.id
                cx, cy, rx, ry = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[2] - b[0]) / 2, (b[3] - b[1]) / 2
                u, v = abs(ev.x - cx), abs(ev.y - cy)
                near = (min(abs(rx - u), abs(ry - v)) <= pad if o.kind == "rect"
                        else abs(np.hypot(u / max(rx, 1), v / max(ry, 1)) - 1) * min(rx, ry) <= pad)
                if near:
                    return "object", o.id
        for la, _ in reversed(layers):
            if inside(self._box(("legend", la.id))):
                return "legend", la.id
        for la, _ in reversed(layers):
            for kind in ("title", "xlabel", "ylabel"):
                if inside(self._box((kind, la.id)), 2):
                    return kind, la.id
        ids = {p.id for la in self.graph.layers for p in la.plots}
        for la, ax in reversed(layers):
            arts = [a for a in ax.get_children() if a.get_gid() in ids and a.get_visible()]
            for a in sorted(arts, key=lambda a: -a.get_zorder()):
                if a.contains(ev)[0]:
                    return "plot", a.get_gid()
            if la.inset and ax.bbox.contains(ev.x, ev.y):
                return "layer", la.id
        for la, _ in reversed(layers):
            for kind in ("x", "y"):
                b = self._box((kind, la.id))
                if inside(b, 2) and not self._axes(la.id).bbox.padded(-pad).contains(ev.x, ev.y):
                    return kind, la.id
        for la, ax in layers:
            if ax.bbox.contains(ev.x, ev.y):
                return "layer", la.id
        return None

    def _pressed(self, ev):
        if self.toolbar.mode or not self.axes:
            return
        if self.editor is not None:
            self.editor.finish()
        self.canvas.setFocus()
        if ev.button == 3:
            key = self.hit(ev)
            self.select(key)
            at = QCursor.pos()
            QTimer.singleShot(0, self, lambda: self.menu(key, (ev.x, ev.y)).exec(at))
            return
        if ev.button != 1:
            return
        if self.tool == "text":
            self.add_text(ev.x, ev.y)
            return
        base = dict(start=(ev.x, ev.y), delta=(0, 0), moving=False, handle=None)
        if self.tool == "reader":
            return self.reader.click(ev, self._shift(ev))
        if self.tool in (*DRAW, "mask", "region"):
            self._drag = base | {"what": "draw"}
            return
        part = self.region.grab(ev)
        if part:
            ax = self._axes(self.region.layer_id)
            px = [float(ax.transData.transform((v, ax.get_ylim()[0]))[0]) for v in self.region.range]
            if px[0] > px[1]:  # reversed axis
                px.reverse()
            self._drag = base | {"what": "region", "part": part, "px": px}
            return
        if ev.dblclick:
            self._drag = None
            self.edit(self.hit(ev), ev)
            return
        reach = 7 * self.canvas.device_pixel_ratio
        for name, (x, y) in self.handles().items():
            if max(abs(ev.x - x), abs(ev.y - y)) <= reach:
                self._drag = base | {"what": "resize", "handle": name, "key": self.sel, "box": self._box(self.sel)}
                return
        key, before = self.hit(ev), self.sel
        self.select(key)
        turn = next((la.id for la, ax in zip(self.graph.layers, self.axes) if ax.name == "3d" and ax.bbox.contains(ev.x, ev.y)
                     and (key is None or key[0] in ("layer", "plot"))), None)
        if turn:
            la = self.graph.layer(turn)
            self._drag = base | {"what": "turn", "key": turn, "view": (la.elev, la.azim)}
            return
        # A layer must be selected first, so that a stray drag does not move the whole plot.
        if key and (key[0] in ("object", "legend", "title", "xlabel", "ylabel") or (key[0] == "layer" and key == before)):
            self._drag = base | {"what": "move", "key": key}

    def _moved(self, ev):
        self.readout.emit(f"x = {self.value(ev.inaxes, 'x', ev.xdata)}   y = {self.value(ev.inaxes, 'y', ev.ydata)}" if ev.inaxes and ev.inaxes.name == "rectilinear" else "")
        d = self._drag
        if d is None:
            if self.tool == "select" and self.axes and not ev.button:
                self._hover(ev)
            return
        dx, dy = ev.x - d["start"][0], ev.y - d["start"][1]
        if not d["moving"]:
            if max(abs(dx), abs(dy)) < 4 * self.canvas.device_pixel_ratio:
                return
            d["moving"] = True
            if d["what"] == "move":
                d["ghost"] = self._lift(self._artists(d["key"]))
        line = (d["what"] == "draw" and self.tool in ("arrow", "segment")) or d["handle"] in ("p1", "p2")
        if d["what"] == "region":
            return self.region.drag(d["part"], d["px"], dx)
        if d["what"] == "turn":
            self._axes(d["key"]).view_init(*self._turned(d, dx, dy))
            d["delta"] = (dx, dy)
            return self.canvas.draw_idle()
        shift = self._shift(ev)
        if shift and (line or d["what"] == "move"):  # keep it horizontal or vertical
            if d["handle"]:
                other = self.handles()["p2" if d["handle"] == "p1" else "p1"]
                flat = abs(ev.x - other[0]) >= abs(ev.y - other[1])
                dx, dy = (dx, other[1] - d["start"][1]) if flat else (other[0] - d["start"][0], dy)
            else:
                dx, dy = (dx, 0) if abs(dx) >= abs(dy) else (0, dy)
        d["delta"] = (dx, dy)
        self.canvas.update()

    @staticmethod
    def value(ax, which, v, digits=6) -> str:
        """A position on an axis, as text."""
        kind = getattr(ax, "ord_dates", {}).get(which)
        return dates.show(v, kind) if kind else f"{v:.{digits}g}"

    def _turned(self, d, dx, dy):
        box = self._axes(d["key"]).bbox
        elev, azim = d["view"]
        return float(np.clip(elev - 180 * dy / box.height, -90, 90)), float((azim - 180 * dx / box.width + 180) % 360 - 180)

    @staticmethod
    def _shift(ev) -> bool:
        return ev.guiEvent is not None and bool(ev.guiEvent.modifiers() & Qt.KeyboardModifier.ShiftModifier)

    def _hover(self, ev):
        S = Qt.CursorShape
        part = self.region.grab(ev)
        if part:
            return self.canvas.setCursor(S.SizeAllCursor if part == "m" else S.SizeHorCursor)
        reach = 7 * self.canvas.device_pixel_ratio
        for name, (x, y) in self.handles().items():
            if max(abs(ev.x - x), abs(ev.y - y)) <= reach:
                shape = {"nw": S.SizeFDiagCursor, "se": S.SizeFDiagCursor, "ne": S.SizeBDiagCursor, "sw": S.SizeBDiagCursor,
                         "n": S.SizeVerCursor, "s": S.SizeVerCursor, "e": S.SizeHorCursor, "w": S.SizeHorCursor}.get(name, S.CrossCursor)
                return self.canvas.setCursor(shape)
        # Testing every curve on each mouse move is slow for big data, so look only at what can be dragged.
        inside = lambda b: b is not None and b[0] <= ev.x <= b[2] and b[1] <= ev.y <= b[3]
        keys = [("object", i) for i in self.figure.parts["shapes"]] + [("legend", i) for i in self.figure.parts["legends"]]
        keys += [(k, la.id) for la in self.graph.layers for k in ("title", "xlabel", "ylabel")]
        self.canvas.setCursor(S.SizeAllCursor if any(inside(self._box(k)) for k in keys) else S.ArrowCursor)

    def _lift(self, artists) -> QImage:
        """Picture of these artists alone; the canvas is redrawn without them."""
        self.figure.set_layout_engine("none")  # or the layout would close the gap they leave
        w, h = self.canvas.get_width_height(physical=True)
        r = RendererAgg(w, h, self.figure.dpi)
        for a in artists:
            a.draw(r)
            a.set_visible(False)
        img = QImage(bytes(r.buffer_rgba()), w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        img.setDevicePixelRatio(self.canvas.device_pixel_ratio)
        self.canvas.draw()
        for a in artists:
            a.set_visible(True)
        return img

    def _released(self, ev):
        d, self._drag = self._drag, None
        if d and d["what"] == "region":
            self.region.calculate()
        elif d and self.tool in ("mask", "region"):
            self._box_done(d["start"], (ev.x, ev.y), d["moving"], self._shift(ev))
        elif d and d["moving"]:
            dx, dy = d["delta"]
            if d["what"] == "draw":
                self._draw_shape(d["start"], (d["start"][0] + dx, d["start"][1] + dy))
            elif d["what"] == "move":
                self.move(d["key"], dx, dy)
            elif d["what"] == "turn":
                la = self.graph.layer(d["key"])
                la.elev, la.azim = self._turned(d, dx, dy)
                self.doc.commit("Rotate")
            else:
                self._resize(d)
        elif d and d["what"] == "draw":
            self.set_tool("select")
        QTimer.singleShot(0, self, self.keep_limits)

    # -- moving and resizing ------------------------------------------------------
    def _freeze(self):
        """Fix the layers where they are now, so moving a label does not make the automatic layout shift them."""
        for la, ax in zip(self.graph.layers, self.axes):
            if la.rect is None:
                la.rect = [float(v) for v in ax.get_position().bounds]

    def move(self, key, dx, dy):
        kind, i = key
        g = self.graph
        if kind == "object":
            o = g.shape(i)
            t = shape_transform(o, g, self.axes, self.figure)
            (o.x, o.y), (o.x2, o.y2) = t.inverted().transform(self._ends(o) + (dx, dy)).tolist()
        elif kind in ("xlabel", "ylabel") and self._axes(i).name == "3d":
            return self.refresh()  # matplotlib places these itself
        elif kind == "legend":
            b = self._box(key)
            g.layer(i).legend_pos = self._axes(i).transAxes.inverted().transform((b[0] + dx, b[3] + dy)).tolist()
        elif kind in ("title", "xlabel", "ylabel"):
            self._freeze()
            la, ax, text = g.layer(i), self._axes(i), self._artists(key)[0]
            t = text.get_transform()
            at = t.transform(text.get_position()) + (dx, dy)
            if kind == "title":
                la.title_pos = t.inverted().transform(at).tolist()
            else:
                getattr(la, kind[0]).label_pos = ax.transAxes.inverted().transform(at).tolist()
        elif kind == "layer":
            x0, y0, x1, y1 = self._box(key)
            self._place_layer(i, (x0 + dx, y0 + dy, x1 + dx, y1 + dy))
        else:
            return
        self.doc.commit("Move")

    def _place_layer(self, lid, box):
        self._freeze()
        g = self.graph
        (x0, y0), (x1, y1) = self.figure.transFigure.inverted().transform([box[:2], box[2:]]).tolist()
        for la in g.mates(g.layer(lid)):
            la.rect = [x0, y0, x1 - x0, y1 - y0]

    def _resized(self, d):
        x0, y0, x1, y1 = d["box"]
        dx, dy = d["delta"]
        h, least = d["handle"], 12
        if "w" in h:
            x0 = min(x0 + dx, x1 - least)
        if "e" in h:
            x1 = max(x1 + dx, x0 + least)
        if "s" in h:
            y0 = min(y0 + dy, y1 - least)
        if "n" in h:
            y1 = max(y1 + dy, y0 + least)
        return x0, y0, x1, y1

    def _moved_ends(self, d):
        a, b = self._ends(self.graph.shape(d["key"][1]))
        return (a + d["delta"], b) if d["handle"] == "p1" else (a, b + d["delta"])

    def _resize(self, d):
        kind, i = d["key"]
        g = self.graph
        o = g.shape(i) if kind == "object" else None
        if o is not None and o.kind != "text":
            t = shape_transform(o, g, self.axes, self.figure).inverted()
            if d["handle"] in ("p1", "p2"):
                ends = self._moved_ends(d)
            else:
                n = self._resized(d)
                ends = [n[:2], n[2:]]
            (o.x, o.y), (o.x2, o.y2) = t.transform(np.array(ends)).tolist()
        elif kind == "layer":
            self._place_layer(i, self._resized(d))
        else:  # text and legends: the letters get bigger or smaller
            b, n = d["box"], self._resized(d)
            k = (n[2] - n[0] + n[3] - n[1]) / (b[2] - b[0] + b[3] - b[1])
            if o is not None:
                o.size = round(min(max(o.size * k, 4), 200), 1)
            else:
                leg = self.figure.parts["legends"][i][0]
                g.layer(i).legend_size = round(min(max(leg._fontsize * k, 4), 100), 1)
        self.doc.commit("Resize")

    def attach(self, oid, how):
        """Change what a shape is tied to without moving it on the page."""
        o = self.graph.shape(oid)
        ends = self._ends(o)
        o.attach = how
        o.layer_id = o.layer_id or self.graph.layers[0].id
        (o.x, o.y), (o.x2, o.y2) = shape_transform(o, self.graph, self.axes, self.figure).inverted().transform(ends).tolist()
        self.doc.commit("Attach")

    # -- measuring and masking ----------------------------------------------------
    def _layer_at(self, x, y) -> int | None:
        return next((i for i in reversed(range(len(self.axes))) if self.axes[i].bbox.contains(x, y)), None)

    def _box_done(self, a, b, moved, shift):
        if self.tool == "region":
            g = self.graph
            k = self._layer_at(*a)
            k = self._layer_at(*b) if k is None else k
            if k is not None:  # two layers can fill the same box; prefer the selected curve's
                box = g.mates(g.layers[k])
                mine = [la for la in box if self.sel and self.sel[0] == "plot" and self.sel[1] in [p.id for p in la.plots]]
                k = g.layers.index((mine or box)[0])
                if self.axes[k].name != "rectilinear":
                    k = None
            self.set_tool("select")
            if moved and k is not None:
                t, box = self.axes[k].transData.inverted(), self.axes[k].bbox
                mid = (box.y0 + box.y1) / 2
                lo, hi = (float(t.transform((np.clip(q[0], box.x0, box.x1), mid))[0]) for q in (a, b))
                if lo != hi:
                    self.region.start(g.layers[k].id, lo, hi)
            return
        if not moved:
            at, d = self.reader.nearest(*a)
            if at and d <= 10 * self.canvas.device_pixel_ratio:
                self.toggle_mask(*at)
            return
        x0, x1, y0, y1 = min(a[0], b[0]), max(a[0], b[0]), min(a[1], b[1]), max(a[1], b[1])
        done = False
        for pid in self._maskable():
            ax, x, y = self.figure.parts["points"][pid]
            with np.errstate(all="ignore"):
                q = ax.transData.transform(np.column_stack([x, y])) if len(x) else np.empty((0, 2))
            rows = np.flatnonzero((q[:, 0] >= x0) & (q[:, 0] <= x1) & (q[:, 1] >= y0) & (q[:, 1] <= y1))
            if len(rows):
                self._ycol(pid).set_mask(rows, not shift)
                done = True
        if done:
            self.doc.commit("Unmask points" if shift else "Mask points")

    def _maskable(self) -> list[str]:
        """The selected curve; otherwise every curve with symbols, so that fitted lines are left alone; otherwise all."""
        ids = self.figure.parts["points"]
        if self.sel and self.sel[0] == "plot" and self.sel[1] in ids:
            return [self.sel[1]]
        return [i for i in ids if self.graph.plot(i).kind in ("scatter", "line+symbol")] or list(ids)

    def _ycol(self, pid):
        p = self.graph.plot(pid)
        return self.doc.project.sheet(p.sheet_id).column(p.y_id)

    def toggle_mask(self, pid, row):
        c = self._ycol(pid)
        on = row not in c.masked
        c.set_mask([row], on)
        self.doc.commit("Mask point" if on else "Unmask point")

    def unmask_all(self):
        cols = {c.id: c for c in map(self._ycol, self.figure.parts["points"]) if c.masked}
        for c in cols.values():
            c.masked = []
        if cols:
            self.doc.commit("Unmask all")

    # -- creating -----------------------------------------------------------------
    def _new_shape(self, kind, a, b) -> Shape:
        g = self.graph
        k = next((i for i in reversed(range(len(self.axes))) if self.axes[i].bbox.contains(*a)), 0)
        o = Shape(kind, layer_id=g.layers[k].id, size=g.font_size)
        (o.x, o.y), (o.x2, o.y2) = self.axes[k].transAxes.inverted().transform([a, b]).tolist()
        return o

    def _draw_shape(self, a, b):
        kind = "line" if self.tool == "segment" else self.tool
        if kind in ("rect", "ellipse"):
            a, b = (min(a[0], b[0]), min(a[1], b[1])), (max(a[0], b[0]), max(a[1], b[1]))
        o = self._new_shape(kind, a, b)
        self.graph.objects.append(o)
        self.set_tool("select")
        self.doc.commit(f"Add {kind}")
        self.select(("object", o.id))

    def add_text(self, x, y):
        self.set_tool("select")

        def done(text):
            if text.strip():
                o = self._new_shape("text", (x, y), (x, y))
                o.text = text.rstrip()
                self.graph.objects.append(o)
                self.doc.commit("Add text")
                self.select(("object", o.id))
        q = self._q(x, y)
        self._type("", QRectF(q.x(), q.y(), 0, 0), self.graph.font_size, done)

    def add_reference(self, kind, at=None):
        """A horizontal or vertical line at an axis value."""
        g = self.graph
        k = self._layer_at(*at) if at else next((i for i, la in enumerate(g.layers) if self.sel and self.sel[1] == la.id), 0)
        k = 0 if k is None else g.layers.index(g.mates(g.layers[k])[0])
        ax = self.axes[k]
        if ax.name != "rectilinear":
            raise ValueError("Reference lines need a graph with ordinary X and Y axes")
        b = ax.bbox
        x, y = ax.transData.inverted().transform(at or ((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2)).tolist()
        o = Shape(kind, x, y, x, y, "data", g.layers[k].id, size=round(g.font_size * 0.85, 1), color="#555555", stroke=1.2, line_style="--")
        g.objects.append(o)
        self.doc.commit("Add reference line")
        self.select(("object", o.id))
        self.properties.emit(("object", o.id))

    # -- columns dragged here from a worksheet ------------------------------------
    def aim(self, at):
        k = self._layer_at(*at) if at else None
        lid = self.graph.mates(self.graph.layers[k])[0].id if k is not None else None
        if lid != self._aim:
            self._aim = lid
            self.canvas.update()

    def drop_columns(self, sheet_id, names, at):
        g, s = self.graph, self.doc.project.sheet(sheet_id)
        k = self._layer_at(*at)
        if s is None or g is None:
            return
        la = g.mates(g.layers[k])[0] if k is not None else g.boxes()[0][0]
        kinds = [p.kind for p in la.plots if p.kind != "band"]
        kind = kinds[-1] if kinds else "line"
        cols = [c for c in s.columns if c.id in names]
        try:
            if not any(c.role == "Y" for c in cols) and not any(c.role == "Z" for c in cols):
                raise ValueError("Drag Y columns. To change what a column is, right-click it and choose Set as.")
            new = plots_for(s, cols, kind)
        except ValueError as exc:
            self.doc.logged.emit(str(exc))
            return
        la.plots += new
        self.doc.commit("Add curves")

    def add_text_centre(self):
        ax = self.axes[0].bbox
        self.add_text((ax.x0 + ax.x1) / 2, (ax.y0 + ax.y1) / 2)

    # -- editing ------------------------------------------------------------------
    def _type(self, text, rect, points, done):
        def finished(t):
            self.editor = None
            done(t)
        self.editor = TextEditor(self.canvas, text, rect, points * self.figure.dpi / 72 / self.canvas.device_pixel_ratio, finished)
        self.editor.destroyed.connect(lambda *_, e=id(self.editor): self._forget(e))

    def _forget(self, which):
        if self.editor is not None and id(self.editor) == which:
            self.editor = None

    def edit(self, key, ev=None):
        """Double-click: edit text in place, show the settings of anything else."""
        if key is None:
            return
        self.select(key)
        kind, i = key
        g = self.graph

        def put(get, attr, old, label):
            def done(t):
                obj = get()
                if obj is not None and t.rstrip() != old:
                    setattr(obj, attr, t.rstrip())
                    self.doc.commit(label)
            return done
        box = self._box(key)
        if kind == "object" and g.shape(i).kind == "text" and box:
            o = g.shape(i)

            def done(t):
                if not t.strip():
                    self.delete(key)
                elif t.rstrip() != o.text:
                    put(lambda: self.graph.shape(i), "text", o.text, "Edit text")(t)
            return self._type(o.text, self._qrect(box), o.size, done)
        if kind in ("title", "xlabel", "ylabel") and box:
            text = self._artists(key)[0]
            obj, attr = (lambda: self.graph.layer(i), "title") if kind == "title" else (lambda: getattr(self.graph.layer(i), kind[0]), "label")
            old = getattr(obj(), attr) or text.get_text()
            c = self._qrect(box)
            return self._type(old, QRectF(c.x(), c.center().y() - 12, min(c.width(), 400), 24) if kind == "ylabel" else c, text.get_fontsize(),
                              put(obj, attr, old, "Edit label"))
        if kind == "legend" and ev is not None:
            leg, ids = self.figure.parts["legends"][i]
            for text, pid in zip(leg.get_texts(), ids):
                b = text.get_window_extent(self.canvas.get_renderer())
                if b.contains(ev.x, ev.y):
                    old = g.plot(pid).label or text.get_text()
                    return self._type(old, self._qrect(b.extents), text.get_fontsize(), put(lambda: self.graph.plot(pid), "label", old, "Edit legend"))
        self.properties.emit(key)

    def delete(self, key):
        kind, i = key
        g = self.graph
        if kind == "object":
            g.objects[:] = [o for o in g.objects if o.id != i]
        elif kind == "plot":
            for la in g.layers:
                la.plots[:] = [p for p in la.plots if p.id != i]
        elif kind == "legend":
            g.layer(i).legend = False
        elif kind == "title":
            g.layer(i).title = ""
        elif kind in ("xlabel", "ylabel"):
            getattr(g.layer(i), kind[0]).show_label = False
        elif kind == "layer" and g.can_remove(g.layer(i)):
            g.remove_layer(g.layer(i))
        else:
            return
        self.select(None)
        self.doc.commit("Delete")

    def key_pressed(self, ev) -> bool:
        k = Qt.Key
        if ev.key() == k.Key_Escape:
            if self._drag:
                self.refresh()
            if self.tool == "select" and not self.sel and self.region.active:
                self.region.close_region()
            self.set_tool("select")
            self.select(None)
            return True
        if self.tool == "reader" and self.reader.key(ev):
            return True
        if not self.sel or ev.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier | Qt.KeyboardModifier.AltModifier):
            return False
        if ev.key() in (k.Key_Delete, k.Key_Backspace):
            self.delete(self.sel)
            return True
        step = {k.Key_Left: (-1, 0), k.Key_Right: (1, 0), k.Key_Up: (0, 1), k.Key_Down: (0, -1)}.get(ev.key())
        if step and self.sel[0] in ("object", "legend", "title", "xlabel", "ylabel", "layer") and self._box(self.sel):
            n = (10 if ev.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1) * self.canvas.device_pixel_ratio
            self.move(self.sel, step[0] * n, step[1] * n)
            return True
        return False

    # -- right-click menu ---------------------------------------------------------
    def menu(self, key, at=None) -> QMenu:
        m = QMenu(self)
        m.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        g = self.graph
        kind, i = key or (None, None)

        def change(label, fn):
            def run():
                fn()
                self.doc.commit(label)
            return run

        def check(menu, text, on, fn):
            a = menu.addAction(text, fn)
            a.setCheckable(True)
            a.setChecked(on)
        if kind == "object":
            o = g.shape(i)
            if o.kind == "text":
                m.addAction("Edit text", lambda: self.edit(key))
            m.addAction("Properties", lambda: self.properties.emit(key))
            m.addAction("Duplicate", lambda: self.duplicate(i))
            if o.kind in REFS:
                m.addSeparator()
                m.addAction("Delete", lambda: self.delete(key))
                return m
            if o.kind in ("arrow", "line"):
                other = "line" if o.kind == "arrow" else "arrow"
                m.addAction(f"Change to {other}", change("Change shape", lambda: setattr(o, "kind", other)))
            sub = m.addMenu("Attach to")
            for text, how in ATTACH:
                check(sub, text, o.attach == how, lambda how=how: self.attach(i, how))
            m.addAction("Bring to front", change("Bring to front", lambda: (g.objects.remove(o), g.objects.append(o))))
            m.addAction("Send to back", change("Send to back", lambda: (g.objects.remove(o), g.objects.insert(0, o))))
        elif kind == "plot":
            p = g.plot(i)
            la = next(x for x in g.layers if p in x.plots)
            m.addAction("Properties", lambda: self.properties.emit(key))
            if p.kind in SIMPLE_KINDS:
                sub = m.addMenu("Change plot to")
                for k in SIMPLE_KINDS:
                    check(sub, KINDS[k], k == p.kind, change("Change plot type", lambda k=k: setattr(p, "kind", k)))
                every = [q for x in g.layers for q in x.plots if q.kind in SIMPLE_KINDS]
                if len(every) > 1:
                    sub = m.addMenu("Change all curves to")
                    for k in SIMPLE_KINDS:
                        sub.addAction(KINDS[k], change("Change plot type", lambda k=k: [setattr(q, "kind", k) for q in every]))
            check(m, "Visible", p.visible, change("Show or hide", lambda: setattr(p, "visible", not p.visible)))
            n = la.plots.index(p)

            def shift(to):
                la.plots.remove(p)
                la.plots.insert(to, p)
            if n < len(la.plots) - 1:
                m.addAction("Bring forward", change("Reorder", lambda: shift(n + 1)))
            if n > 0:
                m.addAction("Send backward", change("Reorder", lambda: shift(n - 1)))
            others = [x for x in g.layers if x is not la]
            if True:
                sub = m.addMenu("Move to")
                for x in others:
                    sub.addAction(f"Layer {g.layers.index(x) + 1}", change("Move curve", lambda x=x: (la.plots.remove(p), x.plots.append(p))))
                if g.layout == "single":
                    sub.addAction("New right Y axis", change("Move curve", lambda: (g.add_right_y().plots.append(p), la.plots.remove(p))))
                sub.addAction("New panel", change("Move curve", lambda: (la.plots.remove(p), g.add_panel().plots.append(p))))
                sub.addAction("New inset layer", change("Move curve", lambda: (g.add_inset().plots.append(p), la.plots.remove(p))))
            if p.id in self.figure.parts["points"] and self._ycol(p.id).masked:
                m.addAction("Unmask all points", change("Unmask points", lambda: setattr(self._ycol(p.id), "masked", [])))
            m.addAction("Go to worksheet", lambda: self.open_sheet.emit(p.sheet_id))
        elif kind == "legend":
            la = g.layer(i)
            m.addAction("Properties", lambda: self.properties.emit(key))
            check(m, "Frame", la.legend_frame, change("Legend frame", lambda: setattr(la, "legend_frame", not la.legend_frame)))
            sub = m.addMenu("Columns")
            for n in (1, 2, 3, 4):
                check(sub, str(n), la.legend_columns == n, change("Legend columns", lambda n=n: setattr(la, "legend_columns", n)))
            m.addAction("Reset position and size", change("Reset legend", lambda: (setattr(la, "legend_pos", None), setattr(la, "legend_size", 0.0))))
        elif kind in ("x", "y"):
            ax = getattr(g.layer(i), kind)
            m.addAction("Properties", lambda: self.properties.emit(key))
            check(m, "Logarithmic", ax.scale == "log", change("Axis scale", lambda: setattr(ax, "scale", "linear" if ax.scale == "log" else "log")))
            check(m, "Reversed", ax.reverse, change("Reverse axis", lambda: setattr(ax, "reverse", not ax.reverse)))
            check(m, "Grid", ax.grid, change("Grid", lambda: setattr(ax, "grid", not ax.grid)))
            check(m, "Axis title", ax.show_label, change("Axis title", lambda: setattr(ax, "show_label", not ax.show_label)))
            m.addAction("Show all data", change("Rescale", lambda: (setattr(ax, "min", None), setattr(ax, "max", None))))
        elif kind in ("title", "xlabel", "ylabel"):
            obj, attr = (g.layer(i), "title_pos") if kind == "title" else (getattr(g.layer(i), kind[0]), "label_pos")
            m.addAction("Edit text", lambda: self.edit(key))
            m.addAction("Reset position", change("Reset position", lambda: setattr(obj, attr, None)))
        elif kind == "layer":
            la = g.layer(i)
            m.addAction("Properties", lambda: self.properties.emit(key))
            check(m, "Legend", la.legend, change("Legend", lambda: setattr(la, "legend", not la.legend)))
        if kind in (None, "layer"):
            m.addAction("Layer contents…", lambda: self.layer_contents(i))
            m.addSeparator()
            m.addAction("Add text here", lambda: self.add_text(*at) if at else self.add_text_centre())
            m.addAction("Add inset layer", change("Add inset layer", g.add_inset))
            here = g.layer(i) if kind == "layer" else g.layers[0]
            if len(g.mates(here)) == 1 and not here.inset:
                m.addAction("Add right Y axis", change("Add right Y axis", lambda: g.add_right_y(here)))
            m.addAction("Add panel", change("Add panel", g.add_panel))
            if self._axes(here.id) is not None and self._axes(here.id).name == "rectilinear":
                m.addAction("Add horizontal line here", lambda: self.add_reference("hline", at))
                m.addAction("Add vertical line here", lambda: self.add_reference("vline", at))
            if len(g.boxes()) > 1:
                m.addMenu(self.panel_menu())
            m.addSeparator()
            m.addAction("Show all data", self.rescale)
            if any(la.rect and not la.inset for la in g.layers):
                m.addAction("Automatic layout", self.automatic_layout)
            m.addAction("Copy image", self.copy)
            m.addAction("Export graph…", self.export_requested.emit)
        if kind and kind not in ("x", "y") and (kind != "layer" or g.can_remove(g.layer(i))):
            m.addSeparator()
            m.addAction("Delete", lambda: self.delete(key))
        return m

    def panel_menu(self) -> QMenu:
        m = QMenu("Arrange panels", self)
        for text, fn in (("Stacked", lambda n: 1), ("Side by side", lambda n: n), ("2 columns", lambda n: 2), ("3 columns", lambda n: 3)):
            m.addAction(text, lambda fn=fn: self.arrange(fn(len(self.graph.boxes()))))
        return m

    def arrange(self, columns, share_x=None):
        g = self.graph
        g.arrange(columns, g.share_x if share_x is None else share_x, g.share_y)
        self.doc.commit("Arrange panels")

    def duplicate(self, oid):
        o = copy.copy(self.graph.shape(oid))
        o.id = new_id()
        d = 16 * self.canvas.device_pixel_ratio
        t = shape_transform(o, self.graph, self.axes, self.figure)
        (o.x, o.y), (o.x2, o.y2) = t.inverted().transform(self._ends(o) + (d, -d)).tolist()
        self.graph.objects.append(o)
        self.doc.commit("Duplicate")
        self.select(("object", o.id))

    def automatic_layout(self):
        for la in self.graph.layers:
            if not la.inset:
                la.rect = la.title_pos = la.x.label_pos = la.y.label_pos = None
        self.doc.commit("Automatic layout")

    def layer_contents(self, lid=None):
        d = LayerContents(self, self.doc.project, self.graph, lid)
        if d.exec():
            d.apply(self.graph)
            self.doc.commit("Layer contents")

    # -- zoom and output ----------------------------------------------------------
    def _now(self):
        return [(a.get_xlim(), a.get_ylim(), a.get_zlim() if a.name == "3d" else (0.0, 1.0)) for a in self.axes]

    def keep_limits(self):
        """Store the result of a pan or zoom in the project, so it is saved and can be undone."""
        if not self.toolbar.mode or self.graph is None:
            return
        now = self._now()
        if len(now) != len(self._limits) or np.allclose(now, self._limits, rtol=1e-9, atol=0):
            return
        for layer, new, old in zip(self.graph.layers, now, self._limits):
            for axis, n, o in ((layer.x, new[0], old[0]), (layer.y, new[1], old[1]), (layer.z, new[2], old[2])):
                if n != o and not (axis is layer.x and layer.plots and layer.plots[0].kind in POLAR):
                    axis.min, axis.max = map(float, sorted(n) if axis.reverse else n)
        self.doc.commit("Zoom")

    def rescale(self):
        for la in self.graph.layers:
            la.x.min = la.x.max = la.y.min = la.y.max = la.z.min = la.z.max = None
        self.doc.commit("Rescale")

    def export(self, path, dpi=300):
        export(self.graph, self.doc.project, path, dpi)

    def copy(self):
        buf = io.BytesIO()
        self.export(buf, 200)
        QGuiApplication.clipboard().setImage(QImage.fromData(buf.getvalue()))
