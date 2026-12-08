"""Side panel for the active graph: axes, plot style and page."""
from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QFormLayout, QLabel,
                               QLineEdit, QPushButton, QScrollArea, QSpinBox, QStackedWidget, QToolButton, QTreeWidget, QTreeWidgetItem,
                               QVBoxLayout, QWidget)

from ..core import dates
from ..core.render import ERRORS, KINDS, PALETTE, STAT, axis_date, plot_label, projection

LINES = [("Solid", "-"), ("Dashed", "--"), ("Dotted", ":"), ("Dash-dot", "-."), ("None", "none")]
MARKERS = [("Circle", "o"), ("Square", "s"), ("Triangle", "^"), ("Diamond", "D"), ("Plus", "+"), ("Cross", "x"), ("Dot", ".")]
SCALES = [("Linear", "linear"), ("Logarithmic", "log")]
FORMATS = [("Automatic", "auto"), ("Decimal: 1000", "decimal"), ("Scientific: 1×10³", "sci"), ("Engineering: 1 k", "eng"), ("Percent: 50%", "percent")]
TICKS = [("Inside", "in"), ("Outside", "out"), ("Both", "inout"), ("None", "none")]
LOCS = [(s.capitalize(), s) for s in ("best", "upper left", "upper right", "lower left", "lower right", "center right")]
MAPS = [(m.capitalize(), m) for m in ("viridis", "cividis", "magma", "inferno", "coolwarm", "gray")]

_LINES = {"line", "line+symbol", "step", "area", "polar", "line3d"}
_SYMBOLS = {"scatter", "line+symbol", "polarscatter", "scatter3d", "bubble", "colormap", "strip"}
_DRAWN = {"arrow", "line", "rect", "ellipse", "hline", "vline"}
_WORDS = {"text", "hline", "vline"}
# Plot settings that apply only to some plot types; the others are hidden.
RELEVANT = {"line_style": _LINES, "line_width": _LINES, "marker": _SYMBOLS, "marker_size": _SYMBOLS, "bins": {"histogram"},
            "cmap": {"contour", "heatmap", "colormap", "surface"}, "text": _WORDS, "size": _WORDS, "yerr_id": set(ERRORS), "xerr_id": set(ERRORS) - {"column"}, "group_id": set(STAT), "show_points": set(STAT) - {"strip"}, "spread": {"meanbar"}, "at_y": {"hline"}, "at_x": {"vline"}, "bold": {"text"}, "italic": {"text"}, "rotation": {"text"},
            "stroke": _DRAWN, "outline": _DRAWN, "filled": {"rect", "ellipse"}, "fill": {"rect", "ellipse"}}
SPREADS = [("Standard deviation", "sd"), ("Standard error", "sem"), ("95% confidence", "ci"), ("None", "none")]
SIGNIF = [("No", ""), ("Welch t-tests", "welch"), ("Mann-Whitney tests", "mw")]
# Section that holds the settings of each thing that can be selected on the page.
SECTION = {"object": "Text and shapes", "plot": "Plot", "legend": "Layer and legend", "title": "Layer and legend", "layer": "Layer and legend",
           "x": "X axis", "xlabel": "X axis", "y": "Y axis", "ylabel": "Y axis"}


class Inspector(QScrollArea):
    select = Signal(object)          # something was clicked in the list of objects
    menu = Signal(object, object)    # key, screen position

    def __init__(self, doc):
        super().__init__()
        self.doc, self.graph_id, self.plot_id = doc, None, None
        self.key = None              # selected on the page
        self.sections = {}
        self._loaders = []
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.stack = QStackedWidget(objectName="inspectorstack")
        hint = QLabel("Select a graph to change its axes and style.", objectName="muted", wordWrap=True, margin=24, alignment=Qt.AlignmentFlag.AlignCenter)
        self.stack.addWidget(hint)
        page = QWidget(objectName="inspector")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 0, 12, 12)
        lay.setSpacing(0)
        self.stack.addWidget(page)
        self.setWidget(self.stack)
        self.layer_box, self.plot_box = QComboBox(), QComboBox()

        f = self._group(lay, "Objects")
        self.objects = QTreeWidget(headerHidden=True, rootIsDecorated=False, indentation=12)
        self.objects.setFixedHeight(170)
        self.objects.itemClicked.connect(lambda it, _: self.select.emit(it.data(0, Qt.ItemDataRole.UserRole)))
        self.objects.itemChanged.connect(self._toggled)
        self.objects.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.objects.customContextMenuRequested.connect(self._object_menu)
        f.addRow(self.objects)

        S = lambda: self.shape
        f = self._group(lay, "Text and shapes")
        self._number(f, "At Y =", S, "y", "at_y", lambda: self._date("y"))
        self._number(f, "At X =", S, "x", "at_x", lambda: self._date("x"))
        self._text(f, "Text", S, "text")
        self._spin(f, "Text size", S, "size", 4, 200, 1)
        self._color_row(f, "Color", S, "color")
        self._check(f, "Bold", S, "bold")
        self._check(f, "Italic", S, "italic")
        self._spin(f, "Rotation (°)", S, "rotation", -360, 360, 15)
        self._spin(f, "Line width", S, "stroke", 0.1, 20, 0.5)
        self._combo(f, "Line", S, "line_style", LINES[:4], "outline")
        self._check(f, "Filled", S, "filled")
        self._color_row(f, "Fill color", S, "fill")
        f = self._group(lay, "Plot")
        f.addRow("Curve", self.plot_box)
        self.plot_box.currentIndexChanged.connect(self._pick_plot)
        P = lambda: self.plot
        self._combo(f, "Type", P, "kind", [(v, k) for k, v in KINDS.items()])
        self._text(f, "Legend text", P, "label", lambda: plot_label(self.plot, doc.project) if self.plot else "")
        self.color = QPushButton()
        self.color.clicked.connect(self._pick_color)
        f.addRow("Color", self.color)
        for a in "yx":
            self._columns(f, f"{a.upper()} error ±", P, f"{a}err_id", f"{a}err_id")
            self._columns(f, f"{a.upper()} error +", P, f"{a}err_hi_id", f"{a}err_id")
            self._columns(f, f"{a.upper()} error −", P, f"{a}err_lo_id", f"{a}err_id")
        self._columns(f, "Group by", P, "group_id", "group_id")
        self._columns(f, "Split by", P, "split_id", "group_id")
        self._combo(f, "Error bars", P, "spread", SPREADS)
        self._check(f, "Show data points", P, "show_points")
        self._combo(f, "Line", P, "line_style", LINES)
        self._spin(f, "Line width", P, "line_width", 0.1, 20, 0.5)
        self._combo(f, "Symbol", P, "marker", MARKERS)
        self._spin(f, "Symbol size", P, "marker_size", 0.5, 40, 1)
        self._spin(f, "Opacity", P, "alpha", 0.05, 1, 0.1)
        self._spin(f, "Histogram bins", P, "bins", 0, 1000, 1, "Automatic")
        self._combo(f, "Color map", P, "cmap", MAPS)
        self._check(f, "Visible", P, "visible")
        self._check(f, "Show in legend", P, "in_legend")
        rm = QPushButton("Remove curve from graph")
        rm.clicked.connect(self._remove)
        f.addRow(rm)

        L = lambda: self.layer
        f = self._group(lay, "Layer and legend")
        f.addRow("Layer", self.layer_box)
        self._loaders.append(lambda f=f: f.setRowVisible(self.layer_box, len(self.graph.layers) > 1))
        self.layer_box.currentIndexChanged.connect(lambda: self.load())
        self._text(f, "Title", L, "title")
        self._check(f, "Show legend", L, "legend")
        self.loc = QComboBox()
        self.loc.addItem("Where you dragged it", None)
        for text, data in LOCS:
            self.loc.addItem(text, data)
        self.loc.currentIndexChanged.connect(self._pick_loc)
        f.addRow("Legend position", self.loc)
        self._loaders.append(self._load_loc)
        self._spin(f, "Legend text size", L, "legend_size", 0, 100, 1, "Automatic")
        self._spin(f, "Legend columns", L, "legend_columns", 1, 10, 1, "1")
        self._check(f, "Legend frame", L, "legend_frame")
        f = self._group(lay, "Compare groups")
        self._combo(f, "Mark differences", L, "signif", SIGNIF)
        f.addRow(QLabel("* p < 0.05, ** p < 0.01, *** p < 0.001, corrected for the number of comparisons (Holm)", objectName="muted", wordWrap=True))
        for name in ("x", "y"):
            A = lambda name=name: getattr(self.layer, name) if self.layer else None
            f = self._group(lay, f"{name.upper()} axis")
            self._text(f, "Label", A, "label")
            D = lambda name=name: self._date(name)
            self._number(f, "From", A, "min", date=D)
            self._number(f, "To", A, "max", date=D)
            self._combo(f, "Scale", A, "scale", SCALES)
            self._number(f, "Tick step", A, "step")
            self._combo(f, "Numbers", A, "format", FORMATS)
            self._spin(f, "Decimals", A, "decimals", -1, 12, 1, "Automatic")
            self._spin(f, "Number size", A, "tick_size", 0, 60, 1, "Automatic")
            self._spin(f, "Number angle", A, "angle", -90, 90, 15)
            self._combo(f, "Ticks", A, "tick_dir", TICKS)
            self._spin(f, "Tick length", A, "tick_len", 0, 30, 1, "Automatic")
            self._check(f, "Minor ticks", A, "minor")
            self._check(f, "Show numbers", A, "numbers")
            self._check(f, "Top line and ticks" if name == "x" else "Right line and ticks", A, "opposite")
            self._text(f, "Top scale =" if name == "x" else "Right scale =", A, "second", lambda name=name: f"e.g. 12398.4/{name}")
            self._text(f, "Its label", A, "second_label")
            self._check(f, "Reversed", A, "reverse")
            self._check(f, "Grid", A, "grid")
            self._check(f, "Show title", A, "show_label")
            self._number(f, "Break from", A, "break_from")
            self._number(f, "Break to", A, "break_to")
        Z = lambda: self.layer.z if self.layer else None
        f = self._group(lay, "Z axis and color scale")
        self._text(f, "Label", Z, "label")
        self._number(f, "From", Z, "min")
        self._number(f, "To", Z, "max")
        self._combo(f, "Scale", Z, "scale", SCALES)
        f = self._group(lay, "Polar")
        self._check(f, "Angles in degrees", L, "degrees")
        self._check(f, "Zero at the top", L, "north")
        self._check(f, "Clockwise", lambda: self.layer.x if self.layer else None, "reverse")
        G = lambda: self.graph
        f = self._group(lay, "Panels")
        self._spin(f, "Side by side", G, "columns", 1, 12, 1, "1")
        self._check(f, "Share X axis", G, "share_x")
        self._check(f, "Share Y axis", G, "share_y")
        self._check(f, "Label (a), (b), (c)", G, "letters")
        f = self._group(lay, "Page")
        self._spin(f, "Width (in)", G, "width", 1, 40, 0.5)
        self._spin(f, "Height (in)", G, "height", 1, 40, 0.5)
        self._spin(f, "Font size", G, "font_size", 4, 40, 1)
        self._check(f, "Show masked points", G, "show_masked")
        lay.addStretch()

    # -- current objects (looked up each time because undo replaces them) ---------
    @property
    def graph(self):
        return next((g for g in self.doc.project.graphs if g.id == self.graph_id), None)

    @property
    def layer(self):
        g, i = self.graph, max(self.layer_box.currentIndex(), 0)
        return g.layers[i] if g and i < len(g.layers) else None

    @property
    def plot(self):
        g = self.graph
        return next((p for la in g.layers for p in la.plots if p.id == self.plot_id), None) if g else None

    @property
    def shape(self):
        g = self.graph
        return g.shape(self.key[1]) if g and self.key and self.key[0] == "object" else None

    def show_graph(self, gid):
        if gid != self.graph_id:
            self.graph_id, self.plot_id, self.key = gid, None, None
        self.load()

    def show_key(self, key):
        """Something was selected on the page: show its settings."""
        self.key = key
        if key is None:
            return self.load()
        g = self.graph
        if key[0] == "plot":
            self.select_plot(key[1])
        elif key[0] != "object" and g and g.layer(key[1]):
            with QSignalBlocker(self.layer_box):
                self.layer_box.setCurrentIndex(g.layers.index(g.layer(key[1])))
        for title, (head, _) in self.sections.items():
            head.setChecked(title in ("Objects", SECTION[key[0]]))
        self.load()

    def _load_objects(self):
        t, g = self.objects, self.graph
        with QSignalBlocker(t):
            t.clear()
            here = None

            def add(parent, text, key, on=None):
                nonlocal here
                it = QTreeWidgetItem(parent, [text])
                it.setData(0, Qt.ItemDataRole.UserRole, key)
                if on is not None:
                    it.setCheckState(0, Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
                if key == self.key:
                    here = it
                return it
            for k, la in enumerate(g.layers):
                top = add(t, f"Layer {k + 1}" + (" (inset)" if la.inset else ""), ("layer", la.id))
                for p in la.plots:
                    add(top, plot_label(p, self.doc.project), ("plot", p.id), p.visible)
                add(top, "Legend", ("legend", la.id), la.legend)
            for o in reversed(g.objects):
                add(t, o.text.split("\n")[0] if o.kind == "text" else {"rect": "Rectangle", "hline": "Horizontal line", "vline": "Vertical line"}.get(o.kind, o.kind.capitalize()), ("object", o.id), o.visible)
            t.expandAll()
            if here:
                t.setCurrentItem(here)
                t.scrollToItem(here)

    def _toggled(self, it, _):
        (kind, i), on = it.data(0, Qt.ItemDataRole.UserRole), it.checkState(0) == Qt.CheckState.Checked

        def run():  # later, because committing rebuilds this list
            g = self.graph
            obj = {"plot": g.plot, "object": g.shape, "legend": g.layer}[kind](i) if g else None
            self._set(lambda: obj, "legend" if kind == "legend" else "visible", on)
        QTimer.singleShot(0, self, run)

    def _object_menu(self, pos):
        it = self.objects.itemAt(pos)
        if it:
            self.menu.emit(it.data(0, Qt.ItemDataRole.UserRole), self.objects.viewport().mapToGlobal(pos))

    def _load_loc(self):
        with QSignalBlocker(self.loc):
            self.loc.setCurrentIndex(0 if self.layer.legend_pos else self.loc.findData(self.layer.legend_loc))
        self.loc.view().setRowHidden(0, not self.layer.legend_pos)

    def _pick_loc(self):
        where = self.loc.currentData()
        if where and self.layer:
            self.layer.legend_loc, self.layer.legend_pos = where, None
            self.doc.commit("Legend position")

    def select_plot(self, pid):
        self.plot_id = pid
        g = self.graph
        if g:
            k = next((i for i, la in enumerate(g.layers) if any(p.id == pid for p in la.plots)), 0)
            with QSignalBlocker(self.layer_box):
                self.layer_box.setCurrentIndex(k)
        self.load()

    def load(self):
        g = self.graph
        self.stack.setCurrentIndex(1 if g else 0)
        if not g:
            return
        plots = [p for la in g.layers for p in la.plots]
        if self.plot is None:
            self.plot_id = plots[0].id if plots else None
        with QSignalBlocker(self.plot_box):
            self.plot_box.clear()
            for p in plots:
                self.plot_box.addItem(plot_label(p, self.doc.project), p.id)
            self.plot_box.setCurrentIndex(self.plot_box.findData(self.plot_id))
        with QSignalBlocker(self.layer_box):
            i = max(self.layer_box.currentIndex(), 0)
            self.layer_box.clear()
            self.layer_box.addItems([f"Layer {k + 1}" for k in range(len(g.layers))])
            self.layer_box.setCurrentIndex(min(i, len(g.layers) - 1))
        c = self._color()
        self.color.setText("" if self.plot and self.plot.color else "Automatic")
        self.color.setStyleSheet(f"background:{c}; border:0; color:{'black' if QColor(c).lightness() > 140 else 'white'};")
        for fn in self._loaders:
            fn()
        la = self.layer
        kinds = {p.kind for p in la.plots}
        for title, on in (("Text and shapes", self.shape is not None), ("Panels", len(g.boxes()) > 1), ("Compare groups", bool(kinds & set(STAT))), ("Polar", projection(la) == "polar"),
                          ("Z axis and color scale", bool(kinds & {"contour", "heatmap", "colormap", "surface", "scatter3d", "line3d"}))):
            head, box = self.sections[title]
            head.setVisible(on)
            box.setVisible(on and head.isChecked())
        self._load_objects()

    def _pick_plot(self):
        self.plot_id = self.plot_box.currentData()
        self.load()

    def _color(self):
        p, k = self.plot, 0
        if p is None:
            return PALETTE[0]
        for la in self.graph.layers:
            for q in la.plots:
                if q is p:
                    return p.color or PALETTE[k % len(PALETTE)]
                k += 1

    def _pick_color(self):
        if self.plot:
            c = QColorDialog.getColor(QColor(self._color()), self)
            if c.isValid():
                self._set(lambda: self.plot, "color", c.name())

    def _remove(self):
        for la in self.graph.layers:
            la.plots[:] = [p for p in la.plots if p.id != self.plot_id]
        self.doc.commit("Remove curve")

    # -- form building ------------------------------------------------------------
    def _set(self, target, attr, value):
        obj = target()
        if obj is not None and getattr(obj, attr) != value:
            setattr(obj, attr, value)
            self.doc.commit("Format graph")

    def _group(self, lay, title):
        head = QToolButton(text=title, objectName="section", checkable=True, checked=title != "Page")
        head.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        head.setSizePolicy(head.sizePolicy().Policy.Expanding, head.sizePolicy().Policy.Fixed)
        box = QWidget()
        f = QFormLayout(box)
        f.setContentsMargins(4, 0, 4, 12)
        f.setVerticalSpacing(8)

        def toggle(on):
            box.setVisible(on)
            head.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)
        head.toggled.connect(toggle)
        toggle(head.isChecked())
        lay.addWidget(head)
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        lay.addWidget(box)
        self.sections[title] = (head, box)
        return f

    def _bind(self, form, label, w, target, attr, show, rule=None):
        if not isinstance(w, QCheckBox):
            w.setSizePolicy(w.sizePolicy().Policy.Expanding, w.sizePolicy().Policy.Fixed)
        form.addRow(label, w)

        def load():
            obj = target()
            w.setEnabled(obj is not None)
            if (rule or attr) in RELEVANT:
                form.setRowVisible(w, obj is None or obj.kind in RELEVANT[rule or attr])
            if obj is not None:
                with QSignalBlocker(w):
                    show(getattr(obj, attr))
        self._loaders.append(load)

    def _text(self, form, label, target, attr, placeholder=None):
        w = QLineEdit(placeholderText="Automatic")
        w.editingFinished.connect(lambda: self._set(target, attr, w.text()))

        def show(v):
            w.setText(v)
            if placeholder:
                w.setPlaceholderText(placeholder())
        self._bind(form, label, w, target, attr, show)

    def _date(self, which) -> str:
        return axis_date(self.layer, self.doc.project, which) if self.layer else ""

    def _columns(self, form, label, target, attr, rule):
        """Choose a column of the plot's sheet."""
        w = QComboBox()
        w.currentIndexChanged.connect(lambda: self._set(target, attr, w.currentData()))

        def show(v):
            w.clear()
            w.addItem("None", None)
            s = self.doc.project.sheet(target().sheet_id)
            for c in s.columns if s else []:
                w.addItem(f"{c.name}: {c.long_name}" if c.long_name else c.name, c.id)
            w.setCurrentIndex(max(0, w.findData(v)))
        self._bind(form, label, w, target, attr, show, rule)

    def _number(self, form, label, target, attr, rule=None, date=lambda: ""):
        text = lambda v: "" if v is None else dates.show(v, date()) if date() else f"{v:.8g}"
        w = QLineEdit(placeholderText="Automatic")

        def done():
            t = w.text().strip()
            try:
                v = (dates.read(t, date()) if date() else float(t)) if t else None
                if t and v is None:
                    raise ValueError
            except ValueError:
                return self.load()
            if v is None and rule:  # a line must be somewhere
                return self.load()
            cur = getattr(target(), attr, None) if target() else None
            if t != text(cur):
                self._set(target, attr, v)
        w.editingFinished.connect(done)
        self._bind(form, label, w, target, attr, lambda v: w.setText(text(v)), rule)

    def _combo(self, form, label, target, attr, items, rule=None):
        w = QComboBox()
        for text, data in items:
            w.addItem(text, data)
        w.currentIndexChanged.connect(lambda: self._set(target, attr, w.currentData()))
        self._bind(form, label, w, target, attr, lambda v: w.setCurrentIndex(w.findData(v)), rule)

    def _spin(self, form, label, target, attr, lo, hi, step, special=""):
        w = QSpinBox() if isinstance(lo, int) and special else QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setSingleStep(step)
        w.setSpecialValueText(special)
        w.setKeyboardTracking(False)
        w.valueChanged.connect(lambda v: self._set(target, attr, v))
        self._bind(form, label, w, target, attr, w.setValue)

    def _color_row(self, form, label, target, attr):
        w = QPushButton()

        def pick():
            c = QColorDialog.getColor(QColor(getattr(target(), attr)), self)
            if c.isValid():
                self._set(target, attr, c.name())
        w.clicked.connect(pick)
        self._bind(form, label, w, target, attr, lambda v: w.setStyleSheet(f"background:{v};"))

    def _check(self, form, label, target, attr):
        w = QCheckBox(label)
        w.toggled.connect(lambda v: self._set(target, attr, v))
        self._bind(form, "", w, target, attr, w.setChecked)
