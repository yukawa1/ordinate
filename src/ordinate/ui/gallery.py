"""The New graph window: pictures of every graph type, those that suit the selected data first."""
from __future__ import annotations

import base64

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import QDialog, QGridLayout, QLabel, QScrollArea, QToolButton, QVBoxLayout, QWidget

from ..core.render import groupings, plots_for
from .thumbs import THUMBS

# (name, plot type, layout)
GROUPS = {
    "Lines and points": [("Line", "line", "single"), ("Scatter", "scatter", "single"), ("Line + symbol", "line+symbol", "single"),
                         ("Step", "step", "single"), ("Area", "area", "single"), ("Column", "column", "single")],
    "Several plots": [("Stacked", "line", "panels"), ("Side by side", "line", "side"), ("Grid", "line", "grid"), ("Double Y", "line", "double_y")],
    "Distributions": [("Histogram", "histogram", "single"), ("Box", "box", "single"), ("Violin", "violin", "single"),
                      ("Mean ± error", "meanbar", "single"), ("Data points", "strip", "single")],
    "Three columns (X, Y, Z)": [("Heatmap", "heatmap", "single"), ("Contour", "contour", "single"), ("Color-mapped", "colormap", "single"),
                                ("Bubble", "bubble", "single"), ("3D scatter", "scatter3d", "single"), ("3D line", "line3d", "single"),
                                ("3D surface", "surface", "single")],
    "Polar": [("Polar line", "polar", "single"), ("Polar scatter", "polarscatter", "single")],
}
ALL = {(k, lay): name for g in GROUPS.values() for name, k, lay in g}
COLUMNS = 6


def problem(sheet, cols, kind, layout) -> str:
    """Why this graph cannot be made from these columns; "" if it can."""
    try:
        plots = plots_for(sheet, cols, kind)
    except ValueError as exc:
        return str(exc)
    if layout != "single" and len(plots) < 2:
        return "Select at least two Y columns"
    return ""


def suggest(sheet, cols) -> list[tuple[str, str]]:
    """The few graphs that suit the selection best, as (plot type, layout)."""
    if any(c.role == "Z" for c in (cols or sheet.columns)):
        out = [("heatmap", "single"), ("surface", "single"), ("contour", "single"), ("scatter3d", "single")]
    else:
        ys = [c for c in cols if c.role == "Y" and not c.is_text] or [c for c in sheet.columns if c.role == "Y" and not c.is_text]
        x = sheet.x_for(ys[0]) if ys else None
        errors = any(sheet.errors_for(y, sheet.x_for(y)) for y in ys)
        if not ys:
            return []
        if groupings(sheet, cols, x):
            out = [("box", "single"), ("meanbar", "single"), ("strip", "single"), ("violin", "single")]
        elif x is not None and x.is_text:
            out = [("column", "single"), ("scatter", "single"), ("box", "single")]
        elif x is None:
            out = [("histogram", "single"), ("box", "single"), ("line", "single")]
        elif x.date:
            out = [("line", "single"), ("line+symbol", "single")]
        else:
            out = [("scatter", "single"), ("line+symbol", "single")] if errors else [("line", "single"), ("scatter", "single"), ("line+symbol", "single")]
        if 2 <= len(ys) <= 8 and (x is None or not x.is_text) and not groupings(sheet, cols, x):
            out += [("line", "panels"), ("line", "side")] + ([("line", "double_y")] if len(ys) == 2 else [])
    return [k for k in out if not problem(sheet, cols, *k)][:COLUMNS]


def thumb(kind, layout) -> QPixmap:
    pm = QPixmap()
    pm.loadFromData(base64.b64decode(THUMBS[kind if layout == "single" else layout]))
    return pm


class Gallery(QDialog):
    def __init__(self, parent, source, templates, can_combine):
        """source: (book name, sheet, selected columns) or None."""
        super().__init__(parent)
        self.setWindowTitle("New graph")
        self.resize(860, 700)
        self.choice = None           # ("plot", kind, layout), ("template", name) or ("combine",)
        self.buttons = {}
        page = QWidget(objectName="inspector")
        v = QVBoxLayout(page)
        v.setContentsMargins(20, 16, 20, 20)
        v.setSpacing(8)
        sheet, cols = (source[1], source[2]) if source else (None, [])
        if source:
            ys = [c for c in cols if c.role in ("Y", "Z")] or [c for c in sheet.columns if c.role in ("Y", "Z")]
            names = ", ".join(c.label for c in ys[:5]) + (" …" if len(ys) > 5 else "")
            text = f"Data: {names or 'no Y columns'}   ({source[0]} › {sheet.name})"
        else:
            text = "Open a workbook first: graphs are made from its columns."
        v.addWidget(QLabel(text, objectName="muted", wordWrap=True))
        best = suggest(sheet, cols) if source else []
        if best:
            self._section(v, "Suggested for your data", [(ALL[k], *k) for k in best], sheet, cols)
        for title, items in GROUPS.items():
            self._section(v, title, items, sheet, cols)
        if templates or can_combine:
            v.addWidget(QLabel("Yours", objectName="headline"))
            grid = QGridLayout()
            extra = ([("Combine graphs", ("combine",), "grid")] if can_combine else []) + [(t, ("template", t), "line+symbol") for t in templates]
            for i, (name, choice, pic) in enumerate(extra):
                b = self._button(name, thumb(pic, "single"), choice)
                b.setEnabled(choice[0] == "combine" or source is not None)
                grid.addWidget(b, i // COLUMNS, i % COLUMNS)
            grid.setColumnStretch(COLUMNS, 1)
            v.addLayout(grid)
        v.addStretch()
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(page)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(area)

    def _section(self, v, title, items, sheet, cols):
        v.addSpacing(6)
        v.addWidget(QLabel(title, objectName="headline"))
        grid = QGridLayout()
        grid.setSpacing(8)
        for i, (name, kind, layout) in enumerate(items):
            b = self._button(name, thumb(kind, layout), ("plot", kind, layout))
            why = problem(sheet, cols, kind, layout) if sheet is not None else "Open a workbook first"
            b.setEnabled(not why)
            b.setToolTip(why or name)
            self.buttons[title, kind, layout] = b
            grid.addWidget(b, i // COLUMNS, i % COLUMNS)
        grid.setColumnStretch(COLUMNS, 1)
        v.addLayout(grid)

    def _button(self, name, pic, choice):
        b = QToolButton(text=name, objectName="gallery")
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        b.setIcon(QIcon(pic))
        b.setIconSize(QSize(96, 72))
        b.clicked.connect(lambda: self._pick(choice))
        return b

    def _pick(self, choice):
        self.choice = choice
        self.accept()
