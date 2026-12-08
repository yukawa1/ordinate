from __future__ import annotations

import os
import sys

import numpy as np
from PySide6.QtCore import QSize, QStandardPaths, Qt
from PySide6.QtGui import QAction, QColor, QFontDatabase, QKeySequence
from PySide6.QtWidgets import (QApplication, QDialog, QDockWidget, QFileDialog, QInputDialog, QMainWindow, QMenu, QMessageBox,
                               QPlainTextEdit, QProgressDialog, QSizePolicy, QTextEdit, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from .. import __version__
from ..core import analysis, batch, operations, templates, worksheet
from ..core import peaks as pk
from ..core.importers import export_csv, import_file
from ..core.model import Graph, Plot, Project, Workbook, cell_text
from ..core.render import PALETTE, STAT, groupings, plot_label, plots_for
from .console import Console
from .dialogs import SIMPLE_KINDS, BatchDialog, CombineDialog, FilterDialog, MergeDialog, ask_params
from .document import Document
from .find_dialog import FindDialog
from .fit_dialog import FitDialog
from .gallery import Gallery
from .global_dialog import GlobalDialog
from .graph_view import GraphView
from .inspector import Inspector
from .measure import curve_data
from . import theme
from .palette import CommandPalette
from .peak_dialog import PeakDialog
from .recovery import Recovery
from .workbook_view import WorkbookView
from .workspace import EmptyState, Workspace

EXT = "Ordinate project (*.ordx)"
DATA = "Data (*.csv *.txt *.dat *.tsv *.asc *.xlsx *.xlsm);;All files (*)"
K = QKeySequence.StandardKey
PLOTS = [("Line", "line", "single"), ("Scatter", "scatter", "single"), ("Line + symbol", "line+symbol", "single"),
         ("Step", "step", "single"), ("Area", "area", "single"), ("Column", "column", "single"), None,
         ("Histogram", "histogram", "single"), ("Box", "box", "single"), ("Violin", "violin", "single"),
         ("Mean with error bars", "meanbar", "single"), ("Data points", "strip", "single"), None,
         ("Double Y", "line", "double_y"), ("Stacked panels", "line", "panels"), ("Side-by-side panels", "line", "side"),
         ("Contour (XYZ)", "contour", "single")]
MORE = [("Grid of Panels", "line", "grid"), None, ("Heatmap (XYZ)", "heatmap", "single"), ("Bubble (XY + size)", "bubble", "single"),
        ("Color-Mapped Scatter (XYZ)", "colormap", "single"), None, ("Polar Line", "polar", "single"), ("Polar Scatter", "polarscatter", "single"), None,
        ("3D Scatter (XYZ)", "scatter3d", "single"), ("3D Line (XYZ)", "line3d", "single"), ("3D Surface (XYZ)", "surface", "single")]
# Panel layouts: number of panels -> (columns, share the X axis).
PANELS = {"panels": lambda n: (1, True), "side": lambda n: (n, False), "grid": lambda n: (2 if n <= 6 else 3, False)}


class NoteView(QTextEdit):
    def __init__(self, doc, note_id):
        super().__init__(acceptRichText=False)
        self.doc, self.item_id = doc, note_id
        self.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        self.refresh()

    def refresh(self):
        text = self.doc.project.item(self.item_id).text
        if text != self.toPlainText():
            self.setPlainText(text)

    def flush(self):
        note = self.doc.project.item(self.item_id)
        if note and note.text != self.toPlainText():
            note.text = self.toPlainText()
            self.doc.commit("Edit notes")

    def focusOutEvent(self, ev):
        super().focusOutEvent(ev)
        self.flush()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.resize(1320, 840)
        self.setAcceptDrops(True)
        self.doc = Document()
        self.recovery = None
        self._last_book = self._find = None
        theme.apply(QApplication.instance())
        self.empty = EmptyState(lambda: self._guard(self.import_data), lambda: self._guard(self.open), lambda: self._guard(self.new_book))
        self.space = Workspace(self.empty)
        self.setCentralWidget(self.space)
        self.tree = QTreeWidget(headerHidden=True, rootIsDecorated=False, indentation=10)
        self.tree.setIconSize(QSize(17, 17))
        self.tree.itemClicked.connect(lambda it, _: self._open_tree(it))
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        self.inspector = Inspector(self.doc)
        self.inspector.select.connect(lambda key: isinstance(self.view, GraphView) and self.view.select(key))
        self.inspector.menu.connect(self._object_menu)
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.log.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.console = Console(self.doc)
        D = Qt.DockWidgetArea
        self.docks = [self._dock("Project", self.tree, D.LeftDockWidgetArea), self._dock("Graph settings", self.inspector, D.RightDockWidgetArea),
                      self._dock("Results", self.log, D.BottomDockWidgetArea), self._dock("Python", self.console, D.BottomDockWidgetArea)]
        self.tabifyDockWidget(self.docks[2], self.docks[3])
        self.docks[2].raise_()
        self.resizeDocks(self.docks[:2], [170, 300], Qt.Orientation.Horizontal)
        self.resizeDocks([self.docks[2]], [170], Qt.Orientation.Vertical)
        self._themed = []
        self._menus()
        # Results and Python stay out of the way until needed.
        for d in self.docks[2:]:
            d.hide()
        self.space.activated.connect(self._activated)
        QApplication.instance().styleHints().colorSchemeChanged.connect(lambda *_: self.retheme())
        self.retheme()
        self.doc.changed.connect(self.refresh)
        self.doc.logged.connect(lambda t: self.statusBar().showMessage(t, 10000))
        self.new_project()

    def _dock(self, title, widget, area):
        d = QDockWidget(title, self)
        d.setObjectName(title)
        d.setWidget(widget)
        d.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        self.addDockWidget(area, d)
        return d

    # -- menus --------------------------------------------------------------------
    def _act(self, menu, text, fn, key=None):
        a = QAction(text, self)
        a.triggered.connect(lambda: self._guard(fn))
        if key:
            a.setShortcut(QKeySequence(key))
        menu.addAction(a)
        return a

    def _guard(self, fn):
        """Expected problems become a message; the project returns to its last good state."""
        try:
            fn()
        except (ValueError, OSError, KeyError, ArithmeticError, np.linalg.LinAlgError, RuntimeError) as exc:
            self.doc.rollback()
            QMessageBox.warning(self, "Ordinate", str(exc) or type(exc).__name__)

    def _menus(self):
        bar = self.menuBar()
        m = bar.addMenu("&File")
        self._act(m, "New Project", lambda: self._may_close() and self.new_project(), K.New)
        self._act(m, "Open…", self.open, K.Open)
        self._act(m, "Save", self.save, K.Save)
        self._act(m, "Save As…", self.save_as, K.SaveAs)
        m.addSeparator()
        self._act(m, "Import Data…", self.import_data, "Ctrl+I")
        self._act(m, "Export Sheet as CSV…", self.export_sheet)
        self._act(m, "Export Graph…", self.export_graph, "Ctrl+E")
        m.addSeparator()
        self._act(m, "Quit", self.close, K.Quit).setMenuRole(QAction.MenuRole.QuitRole)
        m = bar.addMenu("&Edit")
        self.undo_act = self._act(m, "Undo", self.doc.undo, K.Undo)
        self.redo_act = self._act(m, "Redo", self.doc.redo, K.Redo)
        m.addSeparator()
        # No shortcuts here: the focused table or text box handles the keys itself.
        self._act(m, "Copy", self._copy)
        self._act(m, "Paste", lambda: self._book_view().table.paste())
        m = bar.addMenu("&Worksheet")
        self._act(m, "New Workbook", self.new_book, "Ctrl+B")
        self._act(m, "Add Sheet", lambda: self._book_view().add_sheet())
        self._act(m, "Add Column", lambda: self._book_view().add_column(), "Ctrl+D")
        self._act(m, "Delete Columns", lambda: self._book_view().delete_columns())
        m.addSeparator()
        self._act(m, "Set Column Values…", lambda: self._book_view().set_formula(), "Ctrl+Shift+F")
        self._act(m, "Find and Replace…", self.find, K.Find)
        self._act(m, "Dates and Times…", lambda: self._book_view().set_dates())
        self._act(m, "Sort Ascending", lambda: self._book_view().sort(False))
        self._act(m, "Sort Descending", lambda: self._book_view().sort(True))
        m.addSeparator()
        self._act(m, "Filter Rows…", self.filter_rows)
        self._act(m, "Clear Filter", lambda: self._book_view().clear_filter())
        m.addSeparator()
        self._act(m, "Move Columns Left", lambda: self._book_view().move_columns(-1))
        self._act(m, "Move Columns Right", lambda: self._book_view().move_columns(1))
        self._act(m, "Transpose", self.transpose)
        self._act(m, "Stack Columns", self.stack)
        self._act(m, "Merge Sheets…", self.merge)
        bar.addMenu(self.plot_menu("&Plot"))
        self._format = None
        m = bar.addMenu("&Graph")
        self._act(m, "Add Text", lambda: self._graph_view().set_tool("text"))
        self._act(m, "Draw Arrow", lambda: self._graph_view().set_tool("arrow"))
        self._act(m, "Draw Line", lambda: self._graph_view().set_tool("segment"))
        self._act(m, "Draw Rectangle", lambda: self._graph_view().set_tool("rect"))
        self._act(m, "Draw Ellipse", lambda: self._graph_view().set_tool("ellipse"))
        m.addSeparator()
        for text, tool in (("Measure Region", "region"), ("Read Data", "reader"), ("Mask Points", "mask")):
            self._act(m, text, lambda tool=tool: self._graph_view().set_tool(tool))
        self._act(m, "Unmask All Points", lambda: self._graph_view().unmask_all())
        m.addSeparator()
        self._act(m, "Copy Format", self.copy_format)
        self._act(m, "Paste Format", self.paste_format)
        self.apply_menu = m.addMenu("Apply Template")
        self._act(m, "Save as Template…", self.save_template)
        self.delete_menu = m.addMenu("Delete Template")
        m.addSeparator()
        self._act(m, "Layer Contents…", lambda: self._graph_view().layer_contents())
        self._act(m, "Combine Graphs…", self.combine)
        self._act(m, "Add Panel", lambda: (self._graph_view().graph.add_panel(), self.doc.commit("Add panel")))
        self._act(m, "Split Curves into Panels", lambda: (self._graph_view().graph.split(), self.doc.commit("Split into panels")))
        sub = m.addMenu("Arrange Panels")
        for text, n in (("Stacked", 1), ("Side by Side", 0), ("2 Columns", 2), ("3 Columns", 3)):
            self._act(sub, text, lambda n=n: self.arrange(n))
        m.addSeparator()
        self._act(m, "Add Horizontal Reference Line", lambda: self._graph_view().add_reference("hline"))
        self._act(m, "Add Vertical Reference Line", lambda: self._graph_view().add_reference("vline"))
        self._act(m, "Add Inset Layer", lambda: (self._graph_view().graph.add_inset(), self.doc.commit("Add inset layer")))
        self._act(m, "Add Right Y Axis", lambda: (self._graph_view().graph.add_right_y(), self.doc.commit("Add right Y axis")))
        self._act(m, "Rebuild Legend", self.rebuild_legend, "Ctrl+L")
        self._act(m, "Automatic Layout", lambda: self._graph_view().automatic_layout())
        self._act(m, "Show All Data", lambda: self._graph_view().rescale())
        m = am = bar.addMenu("&Analysis")
        self._act(m, "Curve Fit…", self.fit, "Ctrl+Y" if sys.platform == "darwin" else "Ctrl+Shift+Y")
        self._act(m, "Compare Functions…", lambda: self.fit(True))
        self._act(m, "Global Fit…", self.global_fit)
        self._act(m, "Peak Analyzer…", self.peaks)
        m.addSeparator()
        for op in analysis.OPS:
            self._act(m, op.name + ("…" if op.params else ""), lambda op=op: self.run_op(op))
        m.addSeparator()
        self._act(m, "Batch Processing…", self.batch)
        m.addSeparator()
        self._act(m, "Change Parameters…", self.change_op)
        self._act(m, "Recalculate Now", self.recalculate, "F5")
        self._act(m, "Update Automatically On/Off", self.toggle_auto)
        self._act(m, "Make Result Editable", self.unlink_op)
        m = sm = bar.addMenu("&Statistics")
        for name, f in analysis.STATS.items():
            if f is None:
                m.addSeparator()
            else:
                self._act(m, name, lambda name=name, f=f: self.run_stat(name, f))
        m = bar.addMenu("&Tools")
        self._act(m, "New Notes", self.new_note)
        self._act(m, "Run Python Script…", self.run_script)
        m = bar.addMenu("Wi&ndow")
        self._act(m, "Search Commands…", self.search, "Ctrl+K")
        self._act(m, "Show or Hide Results and Python", self.toggle_panel, "Ctrl+J")
        m.addSeparator()
        self._act(m, "One Window", self.space.maximize)
        self._act(m, "Side by Side", self.space.tile)
        self._act(m, "Floating Windows", self.space.cascade)
        m.addSeparator()
        for d in self.docks[:2]:
            m.addAction(d.toggleViewAction())
        self._template_menus()
        m = bar.addMenu("&Help")
        self._act(m, "Licenses", self.licenses)
        self._act(m, "About Ordinate", self.about).setMenuRole(QAction.MenuRole.AboutRole)
        tb = self.addToolBar("Main")
        tb.setObjectName("main")
        tb.setMovable(False)
        tb.setIconSize(QSize(20, 20))
        tb.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)

        def button(icon, text, fn, label=False):
            b = QToolButton(text=text, toolTip=text)
            b.setAccessibleName(text)
            if label:
                b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            if isinstance(fn, QMenu):
                b.setMenu(fn)
                b.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            else:
                b.clicked.connect(lambda: self._guard(fn))
            tb.addWidget(b)
            self._themed.append((b, icon))
            return b

        button("import", "Import", self.import_data, True)
        button("table", "Workbook", self.new_book, True)
        tb.addSeparator()
        button("graph", "New graph", self.new_graph, True).setObjectName("newgraph")
        tb.addSeparator()
        button("fit", "Fit", lambda: self.fit(), True)
        button("analysis", "Analysis", am, True)
        button("stats", "Statistics", sm, True)
        gap = QWidget()
        gap.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(gap)
        key = QKeySequence("Ctrl+K").toString(QKeySequence.SequenceFormat.NativeText)
        button("search", f"Search commands   {key}", self.search, True).setObjectName("search")
        button("panel", "Results and Python", self.toggle_panel)

    def _more(self, m):
        for p in MORE:
            if p is None:
                m.addSeparator()
            else:
                self._act(m, p[0], lambda p=p: self.plot(p[1], p[2]))

    def plot_menu(self, title="Plot"):
        m = QMenu(title, self)
        self._act(m, "New Graph…", self.new_graph, "Ctrl+G" if title.startswith("&") else None)
        m.addSeparator()
        for p in PLOTS:
            if p is None:
                m.addSeparator()
            else:
                self._act(m, p[0], lambda p=p: self.plot(p[1], p[2]))
        self._more(m)
        m.addSeparator()
        self._act(m, "Add to Existing Graph…", self.add_to_graph)
        if title.startswith("&"):
            self.from_menu = m.addMenu("New from Template")
        else:
            self._fill_from(m.addMenu("New from Template"))
        return m

    # -- windows ------------------------------------------------------------------
    def refresh(self):
        items = {x.id: x for x in self.doc.project.items}
        for iid in [i for i in self.windows if i not in items]:
            self.space.remove(self.windows[iid])
        for iid, view in self.windows.items():
            self.space.rename(view, items[iid].name)
            view.refresh()
        self.tree.clear()
        for title, group in (("Workbooks", self.doc.project.books), ("Graphs", self.doc.project.graphs), ("Notes", self.doc.project.notes)):
            if group:
                top = QTreeWidgetItem(self.tree, [title])
                top.setFlags(Qt.ItemFlag.ItemIsEnabled)
                top.setForeground(0, QColor(theme.C["muted"]))
                glyph = theme.icon({"Workbooks": "table", "Graphs": "graph", "Notes": "note"}[title])
                for x in group:
                    it = QTreeWidgetItem(top, [x.name])
                    it.setIcon(0, glyph)
                    it.setData(0, Qt.ItemDataRole.UserRole, x.id)
                    it.setSelected(self.view is not None and x.id == self.view.item_id)
        self.tree.expandAll()
        self.inspector.load()
        for act, word, label in ((self.undo_act, "Undo", self.doc.undo_label), (self.redo_act, "Redo", self.doc.redo_label)):
            act.setText(f"{word} {label}".strip())
            act.setEnabled(bool(label))
        name = os.path.basename(self.doc.path) if self.doc.path else "Untitled"
        self.setWindowTitle(f"{name}[*] - Ordinate")
        self.setWindowModified(self.doc.dirty)

    def show_item(self, iid):
        if iid in self.windows:
            self.space.activate(self.windows[iid])
            return self.windows[iid]
        item = self.doc.project.item(iid)
        if item is None:
            return None
        if isinstance(item, Workbook):
            view = WorkbookView(self.doc, iid, self.plot_menu)
            view.edit_filter.connect(lambda: self._guard(self.filter_rows))
        elif isinstance(item, Graph):
            view = GraphView(self.doc, iid)
            view.readout.connect(self.statusBar().showMessage)
            view.selected.connect(lambda key, i=iid: self.inspector.graph_id == i and self.inspector.show_key(key))
            view.properties.connect(self._properties)
            view.open_sheet.connect(self._open_sheet)
            view.measured.connect(lambda out: self._guard(lambda: self.add_measurement(*out)))
            view.export_requested.connect(lambda: self._guard(self.export_graph))
        else:
            view = NoteView(self.doc, iid)
        self.space.add(view, item.name, "table" if isinstance(item, Workbook) else "graph" if isinstance(item, Graph) else "note")
        return view

    @property
    def windows(self) -> dict:
        return {v.item_id: v for v in self.space.views()}

    def _properties(self, key):
        self.docks[1].show()
        self.inspector.show_key(key)

    def _object_menu(self, key, pos):
        if isinstance(self.view, GraphView) and key:
            self.view.select(key)
            self.view.menu(key).exec(pos)

    def _open_sheet(self, sid):
        b = self.doc.project.book_of(sid)
        if b:
            self.show_item(b.id).show_sheet(sid)

    def rebuild_legend(self):
        for la in self._graph_view().graph.layers:
            la.legend, la.legend_pos, la.legend_size, la.legend_columns = True, None, 0.0, 1
            for p in la.plots:
                p.label = ""
        self.doc.commit("Rebuild legend")

    def _activated(self, view):
        if isinstance(view, WorkbookView):
            self._last_book = view.item_id
        if isinstance(view, GraphView):
            self.inspector.show_graph(view.item_id)
        top = self.tree.invisibleRootItem()
        for it in [top.child(i).child(j) for i in range(top.childCount()) for j in range(top.child(i).childCount())]:
            it.setSelected(view is not None and it.data(0, Qt.ItemDataRole.UserRole) == view.item_id)

    @property
    def view(self):
        return self.space.current

    def retheme(self):
        theme.apply(QApplication.instance())
        for w, name in self._themed:
            w.setIcon(theme.icon(name, {"search": theme.C["muted"], "newgraph": theme.C["on_accent"]}.get(w.objectName())))
        self.space.retheme()
        for v in self.windows.values():
            if isinstance(v, GraphView):
                v.retheme()
        self.refresh()

    def toggle_panel(self):
        show = not self.docks[2].isVisible()
        for d in self.docks[2:]:
            d.setVisible(show)
        if show:
            self.docks[2].raise_()

    def commands(self) -> list:
        out = []

        def walk(menu, path):
            for a in menu.actions():
                text = a.text().replace("&", "")
                if a.menu():
                    walk(a.menu(), [*path, text])
                elif text and a.isEnabled():
                    out.append((" › ".join([*path, text]), a.shortcut().toString(QKeySequence.SequenceFormat.NativeText), a.trigger))
        walk(self.menuBar(), [])
        out += [(f"Go to › {x.name}", "", lambda i=x.id: self.show_item(i)) for x in self.doc.project.items]
        return out

    def search(self):
        d = CommandPalette(self, self.commands())
        d.move(self.mapToGlobal(self.rect().center()).x() - d.width() // 2, self.mapToGlobal(self.rect().topLeft()).y() + 90)
        d.show()
        d.edit.setFocus()

    def _book_view(self) -> WorkbookView:
        if not isinstance(self.view, WorkbookView) or self.view.sheet is None:
            raise ValueError("Click a workbook first")
        return self.view

    def _graph_view(self) -> GraphView:
        if not isinstance(self.view, GraphView):
            raise ValueError("Click a graph first")
        return self.view

    def _open_tree(self, it):
        iid = it.data(0, Qt.ItemDataRole.UserRole)
        if iid:
            self.show_item(iid)

    def _tree_menu(self, pos):
        it = self.tree.itemAt(pos)
        iid = it.data(0, Qt.ItemDataRole.UserRole) if it else None
        if not iid:
            return
        m = QMenu(self)
        m.addAction("Open", lambda: self.show_item(iid))
        m.addAction("Rename…", lambda: self._rename(iid))
        m.addAction("Delete", lambda: (self.doc.project.remove(iid), self.doc.commit("Delete")))
        m.exec(self.tree.viewport().mapToGlobal(pos))

    def _rename(self, iid):
        item = self.doc.project.item(iid)
        name, ok = QInputDialog.getText(self, "Rename", "Name:", text=item.name)
        if ok and name.strip():
            item.name = name.strip()
            self.doc.commit("Rename")

    def _copy(self):
        if isinstance(self.view, GraphView):
            self.view.copy()
        elif isinstance(self.view, NoteView):
            self.view.copy()
        else:
            self._book_view().table.copy()

    def write_log(self, text):
        self.log.appendPlainText(text + "\n\n" + "-" * 72)
        for d in self.docks[2:]:
            d.show()
        self.docks[2].raise_()
        self.resizeDocks([self.docks[2]], [210], Qt.Orientation.Vertical)

    # -- files --------------------------------------------------------------------
    def new_project(self):
        p = Project()
        b = p.new_book()
        self.doc.reset(p)
        self.log.clear()
        self.show_item(b.id)

    def start_recovery(self):
        folder = os.path.join(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation), "recovery")
        try:
            self.recovery = Recovery(self, folder)
            self.recovery.offer()
        except OSError as exc:
            self.statusBar().showMessage(f"Automatic backup is off: {exc}", 20000)

    def flush_notes(self):
        for v in list(self.windows.values()):
            if isinstance(v, NoteView):
                v.flush()

    def _may_close(self) -> bool:
        self.flush_notes()
        if not self.doc.dirty:
            return True
        B = QMessageBox.StandardButton
        r = QMessageBox.question(self, "Ordinate", "Save changes to this project?", B.Save | B.Discard | B.Cancel, B.Save)
        return r == B.Discard or (r == B.Save and self.save())

    def open(self):
        if self._may_close():
            path, _ = QFileDialog.getOpenFileName(self, "Open project", "", EXT)
            if path:
                self.load(path)

    def load(self, path):
        self.show_project(Project.load(path), path)

    def show_project(self, p, path, dirty=False):
        self.doc.reset(p, path, dirty)
        self.log.clear()
        for x in p.items:
            self.show_item(x.id)

    def save(self) -> bool:
        return self._save(self.doc.path) if self.doc.path else self.save_as()

    def save_as(self) -> bool:
        path, _ = QFileDialog.getSaveFileName(self, "Save project", "Untitled.ordx", EXT)
        return bool(path) and self._save(path if path.endswith(".ordx") else path + ".ordx")

    def _save(self, path) -> bool:
        self.flush_notes()
        try:
            self.doc.save(path)
            return True
        except OSError as exc:
            QMessageBox.critical(self, "Ordinate", f"The project was not saved.\n{exc}")
            return False

    def import_data(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Import data", "", DATA)
        for p in paths:
            self.import_path(p)

    def import_path(self, path):
        sheets = import_file(path)
        # The untouched starting workbook is replaced rather than left lying around.
        books = self.doc.project.books
        if len(self.doc.project.items) == 1 and books and all(s.nrows == 0 for s in books[0].sheets) and not self.doc._undo:
            self.doc.project.remove(books[0].id)
        b = self.doc.project.new_book(os.path.splitext(os.path.basename(path))[0], empty=True)
        b.sheets = sheets
        self.doc.commit("Import data")
        self.show_item(b.id)

    def export_sheet(self):
        s = self._book_view().sheet
        path, _ = QFileDialog.getSaveFileName(self, "Export sheet", f"{s.name}.csv", "CSV (*.csv)")
        if path:
            export_csv(s, path)

    def export_graph(self):
        v = self._graph_view()
        path, chosen = QFileDialog.getSaveFileName(self, "Export graph", f"{v.graph.name}.pdf",
                                                   "PDF (*.pdf);;SVG (*.svg);;PNG 300 dpi (*.png);;TIFF 300 dpi (*.tiff)")
        if path:
            if not os.path.splitext(path)[1]:
                path += "." + chosen.split("*.")[1].rstrip(")")
            v.export(path)

    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        for p in [u.toLocalFile() for u in ev.mimeData().urls() if u.isLocalFile()]:
            self._guard(lambda p=p: self.open_path(p))

    def open_path(self, path):
        if path.endswith(".ordx"):
            if self._may_close():
                self.load(path)
        else:
            self.import_path(path)

    def closeEvent(self, ev):
        if not self._may_close():
            return ev.ignore()
        if self.recovery:
            self.recovery.finish()
        ev.accept()

    # -- create -------------------------------------------------------------------
    def new_book(self):
        b = self.doc.project.new_book()
        self.doc.commit("New workbook")
        self.show_item(b.id)

    def new_note(self):
        n = self.doc.project.new_note()
        self.doc.commit("New notes")
        self.show_item(n.id)

    def _ycols(self, sheet, selected, need="Y"):
        cols = [c for c in selected if c.role == need] or [c for c in sheet.columns if c.role == need]
        if not cols:
            raise ValueError(f"This sheet has no {need} column. Right-click a column and choose Set as > {need}.")
        return cols

    def _source(self) -> WorkbookView | None:
        """The workbook to plot from: the one in front, otherwise the one used last."""
        if isinstance(self.view, WorkbookView):
            return self.view if self.view.sheet else None
        books = [v for v in self.windows.values() if isinstance(v, WorkbookView) and v.sheet]
        return next((v for v in books if v.item_id == self._last_book), books[0] if len(books) == 1 else None)

    def _make_plots(self, kind) -> list[Plot]:
        v = self._source() or self._book_view()
        return plots_for(v.sheet, v.selected(), kind)

    def new_graph(self):
        v = self._source()
        d = Gallery(self, (v.book.name, v.sheet, v.selected()) if v else None, templates.names(self.template_dir), len(self.doc.project.graphs) > 1)
        if not d.exec() or not d.choice:
            return
        what, *rest = d.choice
        {"plot": self.plot, "template": self.plot_template, "combine": self.combine}[what](*rest)

    def find(self):
        self._book_view()
        if self._find is None:
            self._find = FindDialog(self)
        self._find.show()
        self._find.raise_()
        self._find.what.setFocus()
        self._find.what.selectAll()

    def plot(self, kind, layout="single"):
        plots = self._make_plots(kind)
        if layout == "double_y" and len(plots) < 2:
            raise ValueError("Select two Y columns for a double-Y graph")
        if layout in PANELS and len(plots) < 2:
            raise ValueError("Select at least two Y columns: each gets its own panel")
        n = {"single": 1, "double_y": 2}.get(layout, len(plots))
        g = self.doc.project.new_graph("panels" if layout in PANELS else layout, n)
        for k, p in enumerate(plots):
            g.layers[min(k, n - 1)].plots.append(p)
        if layout in PANELS:
            g.arrange(*PANELS[layout](n))
        if layout != "single":
            for k, p in enumerate(plots):
                p.color = PALETTE[k % len(PALETTE)]
        self.doc.commit("New graph")
        return self.show_item(g.id)

    # -- panels -------------------------------------------------------------------
    def combine(self):
        graphs = self.doc.project.graphs
        if len(graphs) < 2:
            raise ValueError("Make at least two graphs first. Then this puts them on one page.")
        d = CombineDialog(self, graphs)
        if d.exec():
            pr = self.doc.project
            g = pr.combine([pr.item(i) for i in d.chosen()], d.columns, d.share.isChecked())
            g.letters = d.letters.isChecked()
            self.doc.commit("Combine graphs")
            self.show_item(g.id)

    def arrange(self, columns):
        v = self._graph_view()
        v.arrange(columns or len(v.graph.boxes()))

    # -- worksheet tools ----------------------------------------------------------
    def filter_rows(self):
        v = self._book_view()
        if not v.sheet.columns:
            raise ValueError("This sheet has no columns")
        d = FilterDialog(self, v.sheet, (v.selected() or [None])[0])
        if d.exec():
            v.sheet.filters = d.filters()
            v.sheet.apply_filter()  # says so if a condition makes no sense
            self.doc.commit("Filter rows")

    def _new_sheet(self, make, label):
        v = self._book_view()
        sid = make(v.book, v.sheet, v).id
        self.doc.commit(label)
        v.show_sheet(sid)

    def transpose(self):
        self._new_sheet(lambda b, s, v: worksheet.transpose(b, s), "Transpose")

    def stack(self):
        def make(b, s, v):
            sel = [c for c in v.selected() if c.role != "X"]
            return worksheet.stack(b, s, sel if len(sel) > 1 else [c for c in s.columns if c.role == "Y"])
        self._new_sheet(make, "Stack columns")

    def merge(self):
        v = self._book_view()
        if sum(len(b.sheets) for b in self.doc.project.books) < 2:
            raise ValueError("There is no other sheet to merge with")
        d = MergeDialog(self, self.doc.project, v.sheet)
        if d.exec():
            other = self.doc.project.sheet(d.other.currentData())
            if d.how.currentData() == "append":
                self._new_sheet(lambda b, s, _: worksheet.append(b, s, other), "Merge sheets")
            else:
                k1, k2 = v.sheet.column(d.key1.currentData()), other.column(d.key2.currentData())
                self._new_sheet(lambda b, s, _: worksheet.join(b, s, other, k1, k2, d.keep.currentData()), "Merge sheets")

    def add_to_graph(self):
        plots = self._make_plots("line")
        graphs = self.doc.project.graphs
        if not graphs:
            raise ValueError("There is no graph yet")
        name, ok = QInputDialog.getItem(self, "Add to graph", "Graph:", [g.name for g in graphs], editable=False)
        if ok:
            g = next(g for g in graphs if g.name == name)
            g.layers[0].plots += plots
            self.doc.commit("Add to graph")
            self.show_item(g.id)

    # -- templates ----------------------------------------------------------------
    @property
    def template_dir(self) -> str:
        return os.path.join(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation), "templates")

    def _template_menus(self):
        mine = templates.names(self.template_dir)
        self.apply_menu.clear()
        for name in templates.BUILTIN:
            if name not in mine:
                self._act(self.apply_menu, name, lambda n=name: self.apply_template(n))
        if mine:
            self.apply_menu.addSeparator()
        self.delete_menu.clear()
        for name in mine:
            self._act(self.apply_menu, name, lambda n=name: self.apply_template(n))
            self._act(self.delete_menu, name, lambda n=name: self.delete_template(n))
        self.delete_menu.setEnabled(bool(mine))
        self.from_menu.clear()
        self._fill_from(self.from_menu)

    def _fill_from(self, menu):
        mine = templates.names(self.template_dir)
        for name in mine:
            self._act(menu, name, lambda n=name: self.plot_template(n))
        menu.setEnabled(bool(mine))

    def save_template(self):
        g = self._graph_view().graph
        name, ok = QInputDialog.getText(self, "Save as template", "Template name:", text=g.name)
        if not ok:
            return
        B = QMessageBox.StandardButton
        if name.strip() in templates.names(self.template_dir) and QMessageBox.question(
                self, "Ordinate", f"Replace the template “{name.strip()}”?", B.Yes | B.Cancel) != B.Yes:
            return
        name = templates.save(self.template_dir, name, templates.extract(g))
        self._template_menus()
        self.statusBar().showMessage(f"Saved template {name}", 8000)

    def delete_template(self, name):
        B = QMessageBox.StandardButton
        if QMessageBox.question(self, "Ordinate", f"Delete the template “{name}”? This cannot be undone.", B.Yes | B.Cancel, B.Cancel) == B.Yes:
            templates.delete(self.template_dir, name)
            self._template_menus()

    def apply_template(self, name):
        t = templates.load(self.template_dir, name)
        templates.apply(t, self._graph_view().graph)
        self.doc.commit("Apply template")

    def copy_format(self):
        self._format = templates.extract(self._graph_view().graph)
        self.statusBar().showMessage("Copied. Go to another graph and choose Paste Format.", 8000)

    def paste_format(self):
        if self._format is None:
            raise ValueError("First choose Graph > Copy Format on the graph whose look you want")
        templates.apply(self._format, self._graph_view().graph)
        self.doc.commit("Paste format")

    def plot_template(self, name):
        """New graph of the selected columns with a template's plot types, layers and look."""
        t = templates.load(self.template_dir, name)
        kinds = [k for k in templates.kinds(t) if k in SIMPLE_KINDS] or ["line"]
        plots = self._make_plots(kinds[0])
        for k, p in enumerate(plots):
            p.kind = kinds[k % len(kinds)]
        layout, layers = templates.layers_for(t)
        main = [la for la in layers if not la.inset]
        if layout != "single" and len(plots) < 2:
            raise ValueError("This template needs at least two Y columns")
        if layout == "panels":
            main = [type(main[0])() for _ in plots]
        g = self.doc.project.new_graph(layout)
        g.layers = main + [la for la in layers if la.inset]
        for k, p in enumerate(plots):
            main[min(k, len(main) - 1)].plots.append(p)
        templates.apply(t, g)
        self.doc.commit("New graph")
        return self.show_item(g.id)

    def add_measurement(self, kind, pid, out):
        g = next((g for g in self.doc.project.graphs if g.plot(pid)), None)
        p = g.plot(pid) if g else None
        data = curve_data(self.doc.project, p) if p else None
        if data is None:
            raise ValueError("The data of this curve was deleted")
        s, x, y, *_ = data
        if kind == "Quick fit":
            k = next(i for i, la in enumerate(g.layers) if p in la.plots)
            return self.add_fit(out[0], s, x, y, s.column(p.yerr_id) if p.yerr_id else None, g, k, out[1])
        op, sheet = operations.add_measure(self.doc.project, kind, out, s, x, y)
        op.label = plot_label(p, self.doc.project)
        name = sheet.name
        self.doc.project.recalculate([op.id])
        self.doc.commit("Add measurement")
        self.statusBar().showMessage(f"Added to {self.doc.project.book_of(s.id).name}, sheet {name}", 8000)

    # -- analysis -----------------------------------------------------------------
    def current_curve(self):
        """(sheet, x column or None, y column, error column or None, graph or None, layer index)"""
        if isinstance(self.view, GraphView):
            self.inspector.show_graph(self.view.item_id)
            p, g = self.inspector.plot, self.view.graph
            if p is None:
                raise ValueError("This graph has no curves")
            if p.kind in ("histogram", *STAT, "contour", "band", "heatmap", "scatter3d", "line3d", "surface"):
                raise ValueError("Choose a line or scatter curve in the Graph settings panel first")
            s = self.doc.project.sheet(p.sheet_id)
            y = s.column(p.y_id) if s else None
            if y is None:
                raise ValueError("The data of this curve was deleted")
            k = next(i for i, la in enumerate(g.layers) if p in la.plots)
            return s, s.column(p.x_id) if p.x_id else None, y, s.column(p.yerr_id) if p.yerr_id else None, g, k
        v = self._book_view()
        y = self._ycols(v.sheet, v.selected())[0]
        return v.sheet, v.sheet.x_for(y), y, v.sheet.err_for(y), None, 0

    @staticmethod
    def _xy(x, y):
        yv = y.usable()
        if x is not None and x.is_text:
            raise ValueError("The X column contains text")
        return (x.usable() if x else np.arange(1, len(yv) + 1, dtype=float)), yv

    def run_op(self, op):
        s, x, y, _, g, k = self.current_curve()
        self._xy(x, y)
        params = ask_params(self, op)
        if params is None:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            live = operations.add_analysis(self.doc.project, op.name, params, s, x, y)
        finally:
            QApplication.restoreOverrideCursor()
        book, out = self.doc.project.book_of(s.id), self.doc.project.sheet(live.outputs[0][0])
        xs, ys = out.columns[0], out.columns[1]
        if g is not None and op.overlay:
            target = g.layers[k]
        else:
            g = self.doc.project.new_graph()
            target = g.layers[0]
            if op.overlay:
                target.plots.append(Plot("line", s.id, x.id if x else None, y.id))
        target.plots.append(Plot(op.plot, out.id, xs.id, ys.id, label=f"{ys.long_name} {y.label}"))
        self.doc.commit(op.name)
        self.show_item(g.id)
        self.statusBar().showMessage(f"Result in {book.name}, sheet {out.name}", 8000)

    # -- live results -------------------------------------------------------------
    def current_op(self, what="Which result?"):
        if isinstance(self.view, GraphView):
            p = self.inspector.plot
            sid = p.sheet_id if p and self.view.graph.plot(p.id) else None
        else:
            sid = self._book_view().sheet.id
        ops = operations.find(self.doc.project, sid)
        if not ops:
            raise ValueError("This is not a live result. Click a fit or analysis result, or the data it came from.")
        if len(ops) == 1:
            return ops[0]
        names = [f"{k}. {o.name} of {o.label}" + (f", X {o.params['lo']:.5g} to {o.params['hi']:.5g}" if o.kind == "measure" else "")
                 for k, o in enumerate(ops, 1)]
        name, ok = QInputDialog.getItem(self, "Ordinate", what, names, editable=False)
        return ops[names.index(name)] if ok else None

    def change_op(self):
        op = self.current_op()
        if op is None:
            return
        pr = self.doc.project
        if op.kind == "global":
            d = GlobalDialog(self, pr, op.params["sets"], op.params)
            if not (d.exec() and d.result):
                return
            op.params, op.error = d.settings(), ""
            operations.write_global(pr, op, d.result)
            op.stamp = operations.stamp(op, operations.inputs(pr, op))
            self.doc.commit("Change parameters")
            return
        x, y, err = operations.inputs(pr, op)
        if op.kind == "fit":
            d = FitDialog(self, x, y, err, op.label, settings=op.params)
            if not (d.exec() and d.result):
                return
            op.params, op.error = d.settings(), ""
            operations.write_fit(pr, op, d.result)
            op.stamp = operations.stamp(op, (x, y, err))
        elif op.kind == "peaks":
            xc = pr.sheet(op.sheet_id).column(op.x_id) if op.x_id else None
            d = PeakDialog(self, x, y, err, op.label, xc.axis_label if xc else "Row", settings=op.params)
            if not (d.exec() and d.result):
                return
            sid, old = op.outputs[1]
            op.params, op.error = d.settings(), ""
            operations.write_peaks(pr, op, d.result)
            op.stamp = operations.stamp(op, (x, y, err))
            new = [c for c in op.outputs[1][1] if c not in old]
            for g in pr.graphs:  # more peaks than before
                for la in g.layers:
                    if any(q.sheet_id == sid and q.y_id in old[3:] for q in la.plots):
                        la.plots = [*la.plots, *(self._peak_plot(sid, old[0], c, len(old) + i) for i, c in enumerate(new))]
        elif op.kind == "analysis":
            recipe = next(o for o in analysis.OPS if o.name == op.name)
            if not recipe.params:
                raise ValueError(f"{op.name} has no parameters to change")
            params = ask_params(self, recipe, op.params)
            if not params or params == op.params:
                return
            op.params = params
            operations.run(pr, op, (x, y, err))
            op.stamp, op.error = operations.stamp(op, (x, y, err)), ""
        else:
            a, ok = QInputDialog.getText(self, op.name, "X from, to:", text=f"{op.params['lo']:.10g}, {op.params['hi']:.10g}")
            if not ok:
                return
            lo, hi = sorted(float(t) for t in a.split(","))
            op.params = {**op.params, "lo": lo, "hi": hi}
            operations.run(pr, op, (x, y, err))
        self.doc.commit("Change parameters")

    def recalculate(self):
        self.doc.project.recalculate([o.id for o in self.doc.project.operations])
        self.doc.commit("Recalculate")
        bad = [f"{o.name} of {o.label}: {o.error}" for o in self.doc.project.operations if o.error]
        if bad:
            self.write_log("Could not update\n\n" + "\n".join(bad))

    def toggle_auto(self):
        op = self.current_op()
        if op:
            op.auto = not op.auto
            auto, name = op.auto, f"{op.name} of {op.label}"
            self.doc.commit("Automatic update")
            self.statusBar().showMessage(f"{name} now updates {'automatically' if auto else 'only when you choose Recalculate Now'}", 8000)

    def unlink_op(self):
        op = self.current_op("Which result should become editable?")
        if op:
            operations.unlink(self.doc.project, op)
            self.doc.commit("Make result editable")

    def batch(self):
        pr = self.doc.project
        if isinstance(self.view, GraphView):
            p = self.inspector.plot
            book = pr.book_of(p.sheet_id) if p else None
        else:
            book = self._book_view().book
        if book is None or not batch.recipes(pr, book):
            raise ValueError("Fit or analyze one of your files first. Batch processing then repeats the same steps on the others.")
        d = BatchDialog(self, pr, book)
        if d.exec():
            self.run_batch(book.id, **d.options())

    def run_batch(self, book_id, paths, **options):
        box = QProgressDialog("", "Stop", 0, len(paths), self, windowTitle="Batch processing")
        box.setWindowModality(Qt.WindowModality.WindowModal)
        box.setMinimumDuration(300)

        def progress(k, name):
            box.setLabelText(f"{name}   ({k + 1} of {len(paths)})")
            box.setValue(k)
            QApplication.processEvents()
            return not box.wasCanceled()
        try:
            out, problems = batch.run(self.doc.project, book_id, paths, progress=progress, **options)
        finally:
            box.close()
        if out is None:
            return
        oid, n = out.id, out.sheets[0].nrows
        self.doc.commit("Batch processing")
        self.show_item(oid)
        text = f"Batch processing: {n - len(problems)} of {len(paths)} files without problems"
        self.statusBar().showMessage(text, 15000)
        if problems:
            self.write_log(text + "\n\n" + "\n".join(f"{f}: {p}" for f, p in problems))

    def run_stat(self, name, f):
        v = self._book_view()
        cols = [c for c in v.selected() if not c.is_text] if len(v.selected()) else []
        if len(cols) < 2 and name != "Descriptive statistics":
            cols = cols or [c for c in v.sheet.columns if c.role == "Y" and not c.is_text]
        cols = cols or [c for c in v.sheet.columns if c.role == "Y" and not c.is_text]
        if not cols:
            raise ValueError("Select one or more columns with numbers")
        by = groupings(v.sheet, v.selected())
        if len(cols) == 1 and by and any(c.is_text for c in v.selected()):      # values in one column, group names in another
            y, g = cols[0].usable(), by[0]
            names = np.array([g.text(i) if i < len(g.values) else "" for i in range(len(y))])
            self.write_log(f"{name}: {cols[0].label} by {g.label}\n\n" + f([(n, y[names == n]) for n in dict.fromkeys(names.tolist()) if n]))
            return
        self.write_log(f"{name}\n\n" + f([(c.label, c.usable()) for c in cols]))

    def peaks(self):
        s, x, y, err, g, k = self.current_curve()
        xv, yv = self._xy(x, y)
        e = err.numbers() if err else None
        lim = None
        if g is not None and None not in (g.layers[k].x.min, g.layers[k].x.max):
            lim = tuple(sorted((g.layers[k].x.min, g.layers[k].x.max)))
        base = {**pk.DEFAULT, "lo": lim[0] if lim else None, "hi": lim[1] if lim else None}
        pk.prepare(base, xv, yv)  # says so if there is too little data
        d = PeakDialog(self, xv, yv, e, y.label, x.axis_label if x else "Row", lim)
        if d.exec() and d.result:
            self.add_peaks(d.result, s, x, y, err, d.settings())

    @staticmethod
    def _peak_plot(sid, x_id, y_id, i):
        return Plot("line", sid, x_id, y_id, color=PALETTE[(i - 2) % len(PALETTE)], line_width=1.2)

    def add_peaks(self, r, s, x, y, err, settings):
        pr = self.doc.project
        op = operations.add_peaks(pr, r, settings, s, x, y, err)
        sid, ids = op.outputs[1]
        g = pr.new_graph()
        g.layers[0].plots = [Plot("scatter", s.id, x.id if x else None, y.id, color="#8A8F98", marker_size=3),
                             Plot("line", sid, ids[0], ids[1], color="#444444", line_style="--", line_width=1),
                             *(self._peak_plot(sid, ids[0], c, i) for i, c in enumerate(ids[3:], 3))]
        if r.fit:
            g.layers[0].plots.append(Plot("line", sid, ids[0], ids[2], color=PALETTE[0], line_width=2))
        self.doc.commit("Peak Analyzer")
        head = ["Peak", "Center", "FWHM", "Height", "Area", "Area %"]
        lines = ["".join(f"{h:>14}" for h in head)]
        lines += ["".join([f"{i:>14}", *(f"{row[h]:>14.6g}" for h in head[1:])]) for i, row in enumerate(r.rows, 1)]
        self.write_log(f"Peak Analyzer: {y.label}, {settings['shape']}\n\n" + "\n".join(lines) + (f"\n\nR-square {r.fit.r2:.6f}" if r.fit else ""))
        self.show_item(g.id)

    def _curves(self) -> list:
        """What a global fit can use: (sheet, x, y, error column, label, layer number, color, starts ticked)."""
        pr, out = self.doc.project, []
        if isinstance(self.view, GraphView):
            made = {sid for o in pr.operations for sid, _ in o.outputs}
            n = 0
            for k, la in enumerate(self.view.graph.layers):
                for p in la.plots:
                    color = p.color or PALETTE[n % len(PALETTE)]
                    n += 1
                    if p.kind in ("line", "scatter", "line+symbol", "step", "column") and p.sheet_id not in made and curve_data(pr, p):
                        s = pr.sheet(p.sheet_id)
                        out.append((s, s.column(p.x_id) if p.x_id else None, s.column(p.y_id), s.column(p.yerr_id) if p.yerr_id else None,
                                    plot_label(p, pr), k, color))
        else:
            v = self._book_view()
            picked = [c for c in v.selected() if c.role == "Y" and not c.is_text]
            for y in picked if len(picked) > 1 else [c for c in v.sheet.columns if c.role == "Y" and not c.is_text]:
                x = v.sheet.x_for(y)
                if x is None or not x.is_text:
                    out.append((v.sheet, x, y, v.sheet.err_for(y), y.label, 0, PALETTE[len(out) % len(PALETTE)]))
        out = [c for c in out if np.isfinite(c[2].usable()).any()]
        seen: dict = {}
        for c in out:
            seen.setdefault((c[0].id, c[2].id), c)
        return list(seen.values())

    def global_fit(self):
        curves = self._curves()
        if len(curves) < 2:
            raise ValueError("A global fit needs at least two curves. Click a graph that shows them, or select their Y columns.")
        sets, used = [], set()
        for s, x, y, e, label, *_ in curves:
            name, n = label, 2
            while name in used:
                name, n = f"{label} {n}", n + 1
            used.add(name)
            sets.append([s.id, x.id if x else None, y.id, e.id if e else None, name])
        d = GlobalDialog(self, self.doc.project, sets)
        if d.exec() and d.result:
            self.add_global(d.result, d.settings(), {(c[0].id, c[2].id): c[5:7] for c in curves})

    def add_global(self, r, params, where):
        pr = self.doc.project
        g = self.view.graph if isinstance(self.view, GraphView) else None
        op = operations.add_global(pr, r, params)
        sid, ids = op.outputs[1]
        if g is None:
            g = pr.new_graph()
            for s, x, y, e, _ in params["sets"]:
                g.layers[0].plots.append(Plot("scatter", s, x, y, yerr_id=e, color=where[s, y][1]))
        else:
            n = 0
            for la in g.layers:         # new curves must not change the colors of those in later layers
                for p in la.plots:
                    p.color = p.color or PALETTE[n % len(PALETTE)]
                    n += 1
        for k, (s, _, y, _, _) in enumerate(params["sets"]):
            layer, color = where[s, y]
            g.layers[layer].plots.append(Plot("line", sid, ids[2 * k], ids[2 * k + 1], color=color, line_width=2, in_legend=False))
        gid = g.id
        self.doc.commit("Global fit")
        self.write_log(r.report())
        self.show_item(gid)

    def fit(self, compare=False):
        s, x, y, err, g, k = self.current_curve()
        xv, yv = self._xy(x, y)
        n = min(len(xv), len(yv))
        if (np.isfinite(xv[:n]) & np.isfinite(yv[:n])).sum() < 2:
            raise ValueError("There is not enough data to fit")
        lim = None
        if g is not None and None not in (g.layers[k].x.min, g.layers[k].x.max):
            lim = tuple(sorted((g.layers[k].x.min, g.layers[k].x.max)))
        d = FitDialog(self, xv, yv, err.numbers() if err else None, y.label, lim)
        if compare:
            d.compare()
            if d.result is None:
                return
        if d.exec() and d.result:
            self.add_fit(d.result, s, x, y, err, g, k, d.settings())

    def add_fit(self, r, s, x, y, err, g, k, settings):
        pr = self.doc.project
        op = operations.add_fit(pr, r, settings, s, x, y, err)
        cur = pr.sheet(op.outputs[1][0])
        if g is None:
            g = pr.new_graph()
            k = 0
            g.layers[0].plots.append(Plot("scatter", s.id, x.id if x else None, y.id, yerr_id=err.id if err else None))
        cc = [q.id for q in cur.columns]
        used = sum(len(la.plots) for la in g.layers)
        color = PALETTE[used % len(PALETTE)]
        if np.isfinite(cur.columns[2].values).all():
            g.layers[k].plots.append(Plot("band", cur.id, cc[0], cc[2], cc[3], label="95% confidence", color=color))
        g.layers[k].plots.append(Plot("line", cur.id, cc[0], cc[1], color=color, line_width=2))
        report = r.report(y.label)
        self.doc.commit("Curve fit")
        self.write_log(report)
        self.show_item(g.id)

    def run_script(self):
        path, _ = QFileDialog.getOpenFileName(self, "Run Python script", "", "Python (*.py)")
        if path:
            for d in self.docks[2:]:
                d.show()
            self.docks[3].raise_()
            with open(path, encoding="utf-8") as fh:
                self.console.run(fh.read(), echo=f"Running {os.path.basename(path)}")

    def licenses(self):
        path = os.path.join(getattr(sys, "_MEIPASS", ""), "THIRD-PARTY-LICENSES.txt")
        if not hasattr(sys, "_MEIPASS") or not os.path.exists(path):
            raise ValueError("The packaged app lists the licenses of its parts here. Ordinate itself is under the MIT license.")
        d = QDialog(self, windowTitle="Licenses")
        d.resize(760, 640)
        with open(path, encoding="utf-8") as fh:
            text = QPlainTextEdit(fh.read(), readOnly=True)
        text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        QVBoxLayout(d).addWidget(text)
        d.exec()

    def about(self):
        QMessageBox.about(self, "About Ordinate", f"<b>Ordinate {__version__}</b><p>Open-source scientific graphing and data analysis."
                          "<p>MIT license. Built with Qt (LGPL version 3), NumPy, SciPy and matplotlib; see Help &gt; Licenses."
                          "<p>Not affiliated with OriginLab Corporation.")
