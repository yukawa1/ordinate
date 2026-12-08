from __future__ import annotations

import os
import re

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from ..core import batch
from ..core.analysis import Op
from ..core.model import FILTERS
from ..core.render import KINDS, plot_label, plots_for

# Plot types that need only X and Y, so any of them can be turned into another.
BATCH_TYPES = (".csv", ".txt", ".dat", ".tsv", ".asc", ".xlsx", ".xlsm")
SIMPLE_KINDS = ["line", "scatter", "line+symbol", "step", "area", "column", "histogram", "box", "violin", "meanbar", "strip"]


class LayerContents(QDialog):
    """Choose which columns a graph layer shows, in what order."""

    def __init__(self, parent, project, graph, layer_id=None):
        super().__init__(parent)
        self.setWindowTitle(f"Layer contents: {graph.name}")
        self.resize(720, 440)
        self.project = project
        self.plots = {la.id: list(la.plots) for la in graph.layers}
        self.layer, self.kind = QComboBox(), QComboBox()
        for k, la in enumerate(graph.layers):
            self.layer.addItem(f"Layer {k + 1}", la.id)
        self.layer.setCurrentIndex(max(0, self.layer.findData(layer_id)))
        for k in SIMPLE_KINDS:
            self.kind.addItem(KINDS[k], k)
        multi = QListWidget.SelectionMode.ExtendedSelection
        self.left, self.right = QListWidget(selectionMode=multi), QListWidget(selectionMode=multi)
        for b in project.books:
            for s in b.sheets:
                for c in s.columns:
                    if c.role == "Y":
                        it = QListWidgetItem(f"{c.label}   ({b.name} › {s.name})", self.left)
                        it.setData(Qt.ItemDataRole.UserRole, (s.id, c.id))
        existing = [p.kind for la in graph.layers for p in la.plots if p.kind in SIMPLE_KINDS]
        self.kind.setCurrentIndex(self.kind.findData(existing[0] if existing else "line"))
        grid = QGridLayout(self)
        for col, (text, box) in enumerate((("Plot as", self.kind), ("Layer", self.layer))):
            f = QFormLayout()
            f.addRow(text, box)
            grid.addLayout(f, 0, 2 * col)
        grid.addWidget(QLabel("Available data", objectName="muted"), 1, 0)
        grid.addWidget(QLabel("Shown in this layer", objectName="muted"), 1, 2)
        grid.addWidget(self.left, 2, 0)
        grid.addWidget(self.right, 2, 2)
        mid = QVBoxLayout()
        mid.addStretch()
        for text, fn in (("Add →", self.add), ("← Remove", self.remove), ("Move up", lambda: self.shift(-1)), ("Move down", lambda: self.shift(1))):
            b = QPushButton(text, autoDefault=False)
            b.clicked.connect(lambda _=False, fn=fn: fn())
            mid.addWidget(b)
        mid.addStretch()
        grid.addLayout(mid, 2, 1)
        ok = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        ok.accepted.connect(self.accept)
        ok.rejected.connect(self.reject)
        grid.addWidget(ok, 3, 0, 1, 3)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(2, 1)
        self.left.itemDoubleClicked.connect(lambda _: self.add())
        self.right.itemDoubleClicked.connect(lambda _: self.remove())
        self.layer.currentIndexChanged.connect(lambda: self.show_layer())
        self.show_layer()

    @property
    def current(self) -> list:
        return self.plots[self.layer.currentData()]

    def show_layer(self, select=()):
        self.right.clear()
        for p in self.current:
            it = QListWidgetItem(f"{plot_label(p, self.project)}   ({KINDS[p.kind]})", self.right)
            it.setSelected(p.id in select)

    def _chosen(self) -> list:
        return [p for i, p in enumerate(self.current) if self.right.item(i).isSelected()]

    def add(self):
        new = []
        for it in self.left.selectedItems():
            sid, cid = it.data(Qt.ItemDataRole.UserRole)
            s = self.project.sheet(sid)
            new += plots_for(s, [s.column(cid)], self.kind.currentData())
        self.current.extend(new)
        self.show_layer([p.id for p in new])

    def remove(self):
        gone = self._chosen()
        self.current[:] = [p for p in self.current if p not in gone]
        self.show_layer()

    def shift(self, step):
        chosen, ps = self._chosen(), self.current
        for p in chosen if step < 0 else reversed(chosen):
            i = ps.index(p)
            j = i + step
            if 0 <= j < len(ps) and ps[j] not in chosen:
                ps[i], ps[j] = ps[j], ps[i]
        self.show_layer([p.id for p in chosen])

    def apply(self, graph):
        for la in graph.layers:
            la.plots[:] = self.plots.get(la.id, la.plots)


def _ok_cancel(d, text=""):
    box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    if text:
        box.button(QDialogButtonBox.StandardButton.Ok).setText(text)
    box.accepted.connect(d.accept)
    box.rejected.connect(d.reject)
    return box


class CombineDialog(QDialog):
    """Choose graphs to put on one page."""

    def __init__(self, parent, graphs):
        super().__init__(parent)
        self.setWindowTitle("Combine graphs")
        self.resize(380, 420)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Tick the graphs. Drag them into the order you want.", wordWrap=True))
        self.list = QListWidget()
        self.list.setDragDropMode(QListWidget.DragDropMode.InternalMove)
        for g in graphs:
            it = QListWidgetItem(g.name, self.list)
            it.setData(Qt.ItemDataRole.UserRole, g.id)
            it.setFlags((it.flags() | Qt.ItemFlag.ItemIsUserCheckable) & ~Qt.ItemFlag.ItemIsDropEnabled)
            it.setCheckState(Qt.CheckState.Checked if len(graphs) <= 6 else Qt.CheckState.Unchecked)
        lay.addWidget(self.list, 1)
        f = QFormLayout()
        self.how = QComboBox()
        for text, n in (("Side by side", 0), ("Stacked", 1), ("Grid, 2 columns", 2), ("Grid, 3 columns", 3), ("Grid, 4 columns", 4)):
            self.how.addItem(text, n)
        f.addRow("Arrange", self.how)
        self.share = QCheckBox("Share the X axis of graphs above each other")
        self.letters = QCheckBox("Label them (a), (b), (c)", checked=True)
        f.addRow(self.share)
        f.addRow(self.letters)
        lay.addLayout(f)
        lay.addWidget(QLabel("The originals stay as they are.", objectName="muted"))
        lay.addWidget(_ok_cancel(self, "Combine"))

    def chosen(self) -> list[str]:
        items = [self.list.item(i) for i in range(self.list.count())]
        return [it.data(Qt.ItemDataRole.UserRole) for it in items if it.checkState() == Qt.CheckState.Checked]

    @property
    def columns(self) -> int:
        return self.how.currentData() or 99


class FilterDialog(QDialog):
    """Conditions that rows must meet."""

    def __init__(self, parent, sheet, column=None):
        super().__init__(parent)
        self.setWindowTitle("Filter rows")
        self.resize(640, 260)
        self.sheet, self.lines = sheet, []
        self.box = QVBoxLayout()
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Show only rows where all of these are true:"))
        lay.addLayout(self.box)
        add = QPushButton("Add condition", autoDefault=False)
        add.clicked.connect(lambda: self.add())
        lay.addWidget(add, 0, Qt.AlignmentFlag.AlignLeft)
        lay.addStretch()
        lay.addWidget(QLabel("Other rows are hidden and left out of graphs and analysis. Nothing is deleted.", objectName="muted", wordWrap=True))
        lay.addWidget(_ok_cancel(self))
        for f in sheet.filters or [{"col": (column or sheet.columns[0]).id, "op": "gt"}]:
            self.add(f)

    def add(self, f=None):
        f = f or {}
        w = QWidget()
        row = QHBoxLayout(w)
        row.setContentsMargins(0, 0, 0, 0)
        col, op, a, b = QComboBox(), QComboBox(), QLineEdit(str(f.get("a", ""))), QLineEdit(str(f.get("b", "")))
        for c in self.sheet.columns:
            col.addItem(f"{c.name}: {c.long_name}" if c.long_name else c.name, c.id)
        col.setCurrentIndex(max(0, col.findData(f.get("col"))))
        for k, t in FILTERS.items():
            op.addItem(t, k)
        op.setCurrentIndex(max(0, op.findData(f.get("op"))))
        gone = QPushButton("Remove", autoDefault=False)
        word = QLabel("and")
        for x in (col, op, a, word, b, gone):
            row.addWidget(x)

        def show():
            k = op.currentData()
            a.setVisible(k not in ("filled", "blank"))
            for x in (word, b):
                x.setVisible(k in ("between", "outside"))
        op.currentIndexChanged.connect(show)
        show()
        line = (col, op, a, b)
        gone.clicked.connect(lambda: (self.lines.remove(line), w.hide(), w.deleteLater()))
        self.lines.append(line)
        self.box.addWidget(w)

    def filters(self) -> list[dict]:
        return [{"col": c.currentData(), "op": o.currentData(), "a": a.text().strip(), "b": b.text().strip()} for c, o, a, b in self.lines]


class MergeDialog(QDialog):
    """Put two sheets together."""

    def __init__(self, parent, project, sheet):
        super().__init__(parent)
        self.setWindowTitle("Merge sheets")
        self.resize(460, 280)
        self.project, self.sheet = project, sheet
        self.other, self.how, self.key1, self.key2, self.keep = (QComboBox() for _ in range(5))
        for b in project.books:
            for s in b.sheets:
                if s is not sheet:
                    self.other.addItem(f"{b.name} › {s.name}", s.id)
        self.how.addItem("Match rows by a common column", "join")
        self.how.addItem("Add its rows at the end", "append")
        for text, k in (("All rows of this sheet", "left"), ("Only rows found in both", "both"), ("All rows of both", "all")):
            self.keep.addItem(text, k)
        self.form = QFormLayout(self)
        self.form.addRow(f"Merge “{sheet.name}” with", self.other)
        self.form.addRow("How", self.how)
        self.form.addRow("Column here", self.key1)
        self.form.addRow("Column there", self.key2)
        self.form.addRow("Keep", self.keep)
        self.form.addRow(QLabel("The result goes to a new sheet.", objectName="muted"))
        self.form.addRow(_ok_cancel(self, "Merge"))
        self._fill(self.key1, sheet)
        self.other.currentIndexChanged.connect(self._other)
        self.how.currentIndexChanged.connect(self._how)
        self._other()

    @staticmethod
    def _fill(box, s):
        box.clear()
        for c in s.columns:
            box.addItem(f"{c.name}: {c.long_name}" if c.long_name else c.name, c.id)

    def _other(self):
        s = self.project.sheet(self.other.currentData())
        if s:
            self._fill(self.key2, s)
            names = {c.long_name: i for i, c in enumerate(s.columns) if c.long_name}
            for i, c in enumerate(self.sheet.columns):
                if c.long_name in names:
                    self.key1.setCurrentIndex(i)
                    self.key2.setCurrentIndex(names[c.long_name])
                    break

    def _how(self):
        for w in (self.key1, self.key2, self.keep):
            self.form.setRowVisible(w, self.how.currentData() == "join")


class BatchDialog(QDialog):
    """Choose the files to run through the steps already done in one workbook."""

    def __init__(self, parent, project, book):
        super().__init__(parent)
        self.setWindowTitle("Batch processing")
        self.resize(620, 520)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(f"These steps from “{book.name}” will be repeated on every file:", wordWrap=True))
        steps = [f"• {o.name} of {o.label}" + (f", X from {o.params['lo']:.6g} to {o.params['hi']:.6g}" if o.kind == "measure" else
                                               f": {o.params['kind']}" if o.kind == "fit" else "") for o in batch.recipes(project, book)]
        lay.addWidget(QLabel("\n".join(steps[:8] + (["…"] if len(steps) > 8 else [])), objectName="muted"))
        lay.addWidget(QLabel("The files need their columns in the same order.", objectName="muted"))
        self.files = QListWidget(selectionMode=QListWidget.SelectionMode.ExtendedSelection)
        lay.addWidget(self.files, 1)
        row = QHBoxLayout()
        for text, fn in (("Add files…", self._pick), ("Add folder…", self._folder), ("Remove", self._remove)):
            b = QPushButton(text, autoDefault=False)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch()
        lay.addLayout(row)
        n = len(batch.graphs(project, book))
        self.keep = QCheckBox("Keep a workbook for each file", checked=True)
        self.graphs = QCheckBox(f"Make the graph{'s' if n > 1 else ''} for each file", checked=n > 0, enabled=n > 0)
        self.keep.toggled.connect(lambda on: self.graphs.setEnabled(on and n > 0))
        lay.addWidget(self.keep)
        lay.addWidget(self.graphs)
        self.format = QComboBox(enabled=n > 0)
        for text, ext in (("Do not export graphs", None), ("Export graphs as PDF", "pdf"), ("Export graphs as PNG", "png"), ("Export graphs as SVG", "svg")):
            self.format.addItem(text, ext)
        lay.addWidget(self.format)
        self.box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.ok = self.box.button(QDialogButtonBox.StandardButton.Ok)
        self.box.accepted.connect(self._start)
        self.box.rejected.connect(self.reject)
        lay.addWidget(self.box)
        self.export_to = None
        self.add([])

    def add(self, paths):
        have = set(self.paths())
        for p in paths:
            if p not in have:
                it = QListWidgetItem(os.path.basename(p), self.files)
                it.setData(Qt.ItemDataRole.UserRole, p)
                it.setToolTip(p)
        n = self.files.count()
        self.ok.setText(f"Process {n} file{'s' if n != 1 else ''}" if n else "Process")
        self.ok.setEnabled(n > 0)

    def paths(self) -> list[str]:
        return [self.files.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.files.count())]

    def _pick(self):
        self.add(QFileDialog.getOpenFileNames(self, "Add files", "", "Data (*" + " *".join(BATCH_TYPES) + ");;All files (*)")[0])

    def _folder(self):
        d = QFileDialog.getExistingDirectory(self, "Add folder")
        if d:
            key = lambda f: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", f)]  # file2 before file10
            self.add([os.path.join(d, f) for f in sorted(os.listdir(d), key=key)
                      if f.lower().endswith(BATCH_TYPES) and not f.startswith((".", "~"))])

    def _remove(self):
        for it in self.files.selectedItems():
            self.files.takeItem(self.files.row(it))
        self.add([])

    def _start(self):
        if self.format.currentData():
            self.export_to = QFileDialog.getExistingDirectory(self, "Folder for the exported graphs") or None
            if self.export_to is None:
                return
        self.accept()

    def options(self) -> dict:
        return dict(paths=self.paths(), keep=self.keep.isChecked(), with_graphs=self.keep.isChecked() and self.graphs.isChecked(),
                    export_to=self.export_to, ext=self.format.currentData() or "pdf")


def ask_params(parent, op: Op, values: dict | None = None) -> dict | None:
    """Form built from an operation's parameter list; None if cancelled."""
    if not op.params:
        return {}
    d = QDialog(parent)
    d.setWindowTitle(op.name)
    form, get = QFormLayout(d), {}
    for p in op.params:
        if p.choices:
            w = QComboBox()
            w.addItems(p.choices)
            w.setCurrentText((values or {}).get(p.name, p.default))
            get[p.name] = w.currentText
        else:
            if isinstance(p.default, int):
                w = QSpinBox()
                w.setRange(int(max(p.low, -2**31)), int(min(p.high, 2**31 - 1)))
            else:
                w = QDoubleSpinBox()
                w.setDecimals(6)
                w.setRange(p.low, p.high)
            w.setValue((values or {}).get(p.name, p.default))
            get[p.name] = w.value
        form.addRow(p.label, w)
    b = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    b.accepted.connect(d.accept)
    b.rejected.connect(d.reject)
    form.addRow(b)
    return {k: f() for k, f in get.items()} if d.exec() else None
