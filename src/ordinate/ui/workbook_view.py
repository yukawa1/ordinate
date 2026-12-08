from __future__ import annotations

import json

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QEvent, QMimeData, QModelIndex, Qt, Signal
from PySide6.QtGui import QColor, QDrag, QGuiApplication, QKeySequence, QPalette
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QHBoxLayout, QInputDialog, QLabel, QMenu, QMessageBox, QPushButton, QTableView,
                               QTabWidget, QToolButton, QVBoxLayout, QWidget)

from ..core import dates
from ..core.model import ROLES
from .formula_dialog import FormulaDialog
from .theme import C

META = [("Long name", "long_name"), ("Units", "units"), ("Comments", "comments"), ("F(x) =", "formula")]
NM = len(META)
COLUMNS_MIME = "application/x-ordinate-columns"


class SheetModel(QAbstractTableModel):
    def __init__(self, doc, sheet_id):
        super().__init__()
        self.doc, self.sheet_id = doc, sheet_id
        self.sheet = None
        self.rows = None  # rows the filter shows; None = all
        self._mask_cache = {}
        self._shape = (0, 0)
        self.refresh()

    def refresh(self):
        sheet = self.doc.project.sheet(self.sheet_id)
        hidden = next((c.hidden for c in sheet.columns if c.hidden is not None), None) if sheet else None
        self.rows = None if hidden is None else np.flatnonzero(~hidden[:sheet.nrows])
        n = self.shown(sheet) if sheet else 0
        shape = (NM + max(64, (n // 64 + 2) * 64), len(sheet.columns) if sheet else 0)
        if shape != self._shape:
            self.beginResetModel()
            self.sheet, self._shape = sheet, shape
            self.endResetModel()
        else:
            self.sheet = sheet
            if shape[1]:
                self.dataChanged.emit(self.index(0, 0), self.index(shape[0] - 1, shape[1] - 1))
                self.headerDataChanged.emit(Qt.Orientation.Horizontal, 0, shape[1] - 1)

    def shown(self, sheet=None) -> int:
        """Number of data rows on view."""
        return (sheet or self.sheet).nrows if self.rows is None else len(self.rows)

    def data_row(self, row: int) -> int:
        """Row of the data behind a row of the table; negative for the header rows."""
        r = row - NM
        if r < 0 or self.rows is None:
            return r
        return int(self.rows[r]) if r < len(self.rows) else self.sheet.nrows + r - len(self.rows)

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else self._shape[0]

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else self._shape[1]

    def headerData(self, i, orient, role=Qt.ItemDataRole.DisplayRole):
        if (role == Qt.ItemDataRole.ForegroundRole and orient == Qt.Orientation.Horizontal and self.sheet
                and i < len(self.sheet.columns) and self.sheet.columns[i].role == "X"):
            return QColor(C["accent"])
        if role != Qt.ItemDataRole.DisplayRole or self.sheet is None:
            return None
        if orient == Qt.Orientation.Vertical:
            return META[i][0] if i < NM else str(self.data_row(i) + 1)
        if i < len(self.sheet.columns):
            c = self.sheet.columns[i]
            return c.name if c.role == "None" else f"{c.name} ({c.role})"

    def data(self, ix, role=Qt.ItemDataRole.DisplayRole):
        if self.sheet is None or ix.column() >= len(self.sheet.columns):
            return None
        c, r = self.sheet.columns[ix.column()], self.data_row(ix.row())
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            if ix.row() == NM - 1 and c.owner:
                op = self.doc.project.operation(c.owner)
                return f"Live: {op.name.split(' (')[0]}" if op else ""
            if r < 0:
                return getattr(c, META[ix.row()][1])
            if r < len(c.values):
                return c.text(r, role == Qt.ItemDataRole.EditRole)
            return ""
        if role == Qt.ItemDataRole.BackgroundRole:
            if ix.row() == NM - 1 and c.error:
                return QColor(220, 60, 60, 90)
            if r >= 0 and c.masked and r in self._masks(c):
                return QColor(220, 60, 60, 70)
            if r < 0:
                c = QGuiApplication.palette().color(QPalette.ColorRole.Text)
                c.setAlpha(22)
                return c
        if role == Qt.ItemDataRole.ToolTipRole and r >= 0 and r in self._masks(c):
            return "Masked: left out of fits, analysis and statistics"
        if role == Qt.ItemDataRole.ToolTipRole and c.error:
            return c.error
        if role == Qt.ItemDataRole.TextAlignmentRole and r >= 0 and not c.is_text:
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

    @staticmethod
    def _locked(row, col) -> bool:
        """Cells filled by an equation or a live result cannot be typed into."""
        return (row >= NM and bool(col.formula)) or (row >= NM - 1 and bool(col.owner))

    def _masks(self, c) -> set:
        if self._mask_cache.get(c.id, (None,))[0] is not c.masked:
            self._mask_cache[c.id] = (c.masked, set(c.masked))
        return self._mask_cache[c.id][1]

    def flags(self, ix):
        f = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if self.sheet and ix.isValid() and not self._locked(ix.row(), self.sheet.columns[ix.column()]):
            f |= Qt.ItemFlag.ItemIsEditable
        return f

    def setData(self, ix, value, role=Qt.ItemDataRole.EditRole):
        if role != Qt.ItemDataRole.EditRole or str(value) == (self.data(ix, role) or ""):
            return False
        self.set_block({(ix.row(), ix.column()): str(value)}, "Edit cell")
        return True

    def set_block(self, cells: dict, label: str):
        by_col: dict = {}
        for (r, c), t in cells.items():
            col = self.sheet.columns[c]
            if self._locked(r, col):
                continue
            if r < NM:
                setattr(col, META[r][1], t.strip())
            else:
                by_col.setdefault(c, {})[self.data_row(r)] = t
        for c, v in by_col.items():
            self.sheet.columns[c].set_cells(v)
        self.doc.commit(label)


class SheetTable(QTableView):
    """Selected whole columns can be dragged onto a graph."""
    def __init__(self, model, menu_for):
        super().__init__()
        self._menu_for = menu_for
        self.setModel(model)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.horizontalHeader().setDefaultSectionSize(110)
        self.verticalHeader().setDefaultSectionSize(26)
        for w, f in ((self, lambda p: self.viewport().mapToGlobal(p)),
                     (self.horizontalHeader(), lambda p: self.horizontalHeader().mapToGlobal(p))):
            w.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            w.customContextMenuRequested.connect(lambda p, f=f: self._menu_for().exec(f(p)))
        self._pick = None            # where a press on a selected column began
        for w in (self.viewport(), self.horizontalHeader().viewport()):
            w.installEventFilter(self)

    def _column_at(self, w, pos) -> int:
        return self.horizontalHeader().logicalIndexAt(pos) if w is not self.viewport() else self.indexAt(pos).column()

    def eventFilter(self, w, ev):
        t = ev.type()
        if t == QEvent.Type.MouseButtonPress and ev.button() == Qt.MouseButton.LeftButton and not ev.modifiers():
            p = ev.position().toPoint()
            edge = w is not self.viewport() and w.cursor().shape() == Qt.CursorShape.SplitHCursor  # resizing a column
            if not edge and self._column_at(w, p) in {i.column() for i in self.selectionModel().selectedColumns()}:
                self._pick = (w, p)
                return True
        elif self._pick and t == QEvent.Type.MouseMove:
            if (ev.position().toPoint() - self._pick[1]).manhattanLength() >= QApplication.startDragDistance():
                self._pick = None
                self._drag_columns()
            return True
        elif self._pick and t == QEvent.Type.MouseButtonRelease:  # it was only a click
            w0, p = self._pick
            self._pick = None
            c = self._column_at(w0, p)
            if w0 is self.viewport():
                self.setCurrentIndex(self.indexAt(p))
            else:
                self.selectColumn(c)
            return True
        elif t == QEvent.Type.MouseButtonDblClick:
            self._pick = None
        return super().eventFilter(w, ev)

    def column_mime(self) -> QMimeData:
        s = self.model().sheet
        m = QMimeData()
        ids = [s.columns[i.column()].id for i in sorted(self.selectionModel().selectedColumns(), key=lambda i: i.column())]
        m.setData(COLUMNS_MIME, json.dumps({"sheet": s.id, "columns": ids}).encode())
        return m

    def _drag_columns(self):
        d = QDrag(self)
        m = self.column_mime()
        d.setMimeData(m)
        s = self.model().sheet
        ids = json.loads(bytes(m.data(COLUMNS_MIME)))["columns"]
        tag = QLabel(", ".join(c.label for c in s.columns if c.id in ids)[:40])
        tag.setStyleSheet(f"background:{C['accent']}; color:{C['on_accent']}; padding:4px 10px; border-radius:6px;")
        tag.adjustSize()
        d.setPixmap(tag.grab())
        d.exec(Qt.DropAction.CopyAction)

    def keyPressEvent(self, ev):
        if ev.matches(QKeySequence.StandardKey.Copy):
            self.copy()
        elif ev.matches(QKeySequence.StandardKey.Paste):
            self.paste()
        elif ev.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.clear_cells()
        elif ev.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            ix = self.currentIndex()
            if ix.isValid():
                self.setCurrentIndex(self.model().index(min(ix.row() + 1, self.model().rowCount() - 1), ix.column()))
        else:
            super().keyPressEvent(ev)

    def closeEditor(self, editor, hint):
        super().closeEditor(editor, hint)
        ix = self.currentIndex()
        if hint.name == "SubmitModelCache" and ix.isValid() and ix.row() + 1 < self.model().rowCount():
            self.setCurrentIndex(self.model().index(ix.row() + 1, ix.column()))

    def copy(self):
        m = self.model()
        last = NM + m.shown()
        sel = [i for i in self.selectedIndexes() if i.row() < last]
        if not sel:
            return
        rows, cols = sorted({i.row() for i in sel}), sorted({i.column() for i in sel})
        # A whole-column selection copies the numbers, not the header rows.
        if len(rows) == last:
            rows = rows[NM:]
        picked = {(i.row(), i.column()) for i in sel}
        QGuiApplication.clipboard().setText("\n".join(
            "\t".join(str(m.data(m.index(r, c), Qt.ItemDataRole.EditRole)) if (r, c) in picked else "" for c in cols)
            for r in rows))

    def paste(self):
        text = QGuiApplication.clipboard().text()
        ix = self.currentIndex()
        if not text or not ix.isValid():
            return
        sheet = self.model().sheet
        cols = self.selectionModel().selectedColumns()
        r0 = NM if cols else ix.row()
        c0 = min((c.column() for c in cols), default=ix.column())
        rows = [ln.split("\t") for ln in text.rstrip("\r\n").splitlines()]
        while len(sheet.columns) < c0 + max(map(len, rows)):
            sheet.add()
        self.model().set_block({(r0 + i, c0 + j): t for i, row in enumerate(rows) for j, t in enumerate(row)}, "Paste")

    def clear_cells(self):
        last = NM + self.model().shown()
        cells = {(i.row(), i.column()): "" for i in self.selectedIndexes() if i.row() < last}
        if cells:
            self.model().set_block(cells, "Clear cells")


class WorkbookView(QWidget):
    edit_filter = Signal()

    def __init__(self, doc, book_id, plot_menu):
        super().__init__()
        self.doc, self.item_id, self._plot_menu = doc, book_id, plot_menu
        self.tabs = QTabWidget()
        self.tabs.setTabPosition(QTabWidget.TabPosition.South)
        self.tabs.tabBarDoubleClicked.connect(self.rename_sheet)
        add = QToolButton(text="+", toolTip="Add sheet")
        add.clicked.connect(self.add_sheet)
        self.tabs.setCornerWidget(add)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.filterbar = QWidget(objectName="regionbar")
        self.filterbar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        row = QHBoxLayout(self.filterbar)
        row.setContentsMargins(10, 5, 10, 5)
        self.filtertext = QLabel()
        row.addWidget(self.filtertext, 1)
        for text, fn in (("Change", self.edit_filter.emit), ("Clear filter", self.clear_filter)):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, fn=fn: fn())
            row.addWidget(b)
        lay.addWidget(self.filterbar)
        lay.addWidget(self.tabs)
        self.tabs.currentChanged.connect(lambda *_: self._filter_state())
        self.refresh()

    @property
    def book(self):
        return self.doc.project.item(self.item_id)

    @property
    def table(self) -> SheetTable | None:
        return self.tabs.currentWidget()

    @property
    def sheet(self):
        return self.table.model().sheet if self.table else None

    def refresh(self):
        ids = [s.id for s in self.book.sheets]
        have = [self.tabs.widget(i).model().sheet_id for i in range(self.tabs.count())]
        if ids != have:
            current = self.table.model().sheet_id if self.table else None
            while self.tabs.count():
                w = self.tabs.widget(0)
                self.tabs.removeTab(0)
                w.deleteLater()
            for s in self.book.sheets:
                self.tabs.addTab(SheetTable(SheetModel(self.doc, s.id), self.context_menu), s.name)
            if current in ids:
                self.tabs.setCurrentIndex(ids.index(current))
        for i, s in enumerate(self.book.sheets):
            self.tabs.setTabText(i, s.name)
            self.tabs.widget(i).model().refresh()
            for j, c in enumerate(s.columns):
                if c.date and self.tabs.widget(i).columnWidth(j) == 110:   # still the default
                    self.tabs.widget(i).setColumnWidth(j, 165)
        self._filter_state()

    def _filter_state(self):
        m = self.table.model() if self.table else None
        on = m is not None and m.rows is not None
        self.filterbar.setVisible(on)
        if on:
            self.filtertext.setText(f"Filter: {len(m.rows)} of {m.sheet.nrows} rows. The others are left out of graphs and analysis.")

    def clear_filter(self):
        if self.sheet and self.sheet.filters:
            self.sheet.filters = []
            self.doc.commit("Clear filter")

    def show_sheet(self, sheet_id):
        for i, s in enumerate(self.book.sheets):
            if s.id == sheet_id:
                self.tabs.setCurrentIndex(i)

    def selected(self) -> list:
        """Columns with any selected cell, in sheet order."""
        if not self.sheet:
            return []
        idx = sorted({c for rng in self.table.selectionModel().selection() for c in range(rng.left(), rng.right() + 1)})
        return [self.sheet.columns[i] for i in idx if i < len(self.sheet.columns)]

    def context_menu(self) -> QMenu:
        m = QMenu(self)
        m.addMenu(self._plot_menu())
        roles = m.addMenu("Set as")
        for r in ROLES:
            roles.addAction(r, lambda r=r: self.set_role(r))
        m.addAction("Dates and times…", self.set_dates)
        m.addAction("Set column values…", self.set_formula)
        m.addSeparator()
        m.addAction("Mask cells", lambda: self.mask(True))
        m.addAction("Unmask cells", lambda: self.mask(False))
        m.addSeparator()
        m.addAction("Add column", self.add_column)
        m.addAction("Delete columns", self.delete_columns)
        m.addAction("Move left", lambda: self.move_columns(-1))
        m.addAction("Move right", lambda: self.move_columns(1))
        m.addAction("Filter rows…", self.edit_filter.emit)
        m.addSeparator()
        m.addAction("Sort sheet ascending", lambda: self.sort(False))
        m.addAction("Sort sheet descending", lambda: self.sort(True))
        return m

    def add_sheet(self):
        s = self.book.add_sheet(f"Sheet{len(self.book.sheets) + 1}")
        s.add(role="X")
        s.add()
        sid = s.id
        self.doc.commit("Add sheet")
        self.show_sheet(sid)

    def rename_sheet(self, i):
        if i < 0:
            return
        name, ok = QInputDialog.getText(self, "Rename sheet", "Name:", text=self.book.sheets[i].name)
        if ok and name.strip():
            self.book.sheets[i].name = name.strip()
            self.doc.commit("Rename sheet")

    def add_column(self):
        self.sheet.add()
        self.doc.commit("Add column")

    def delete_columns(self):
        sel = self.selected()
        if sel:
            self.sheet.columns[:] = [c for c in self.sheet.columns if c not in sel]
            self.doc.commit("Delete columns")

    def move_columns(self, step):
        cols, sel = self.sheet.columns, self.selected()
        for c in sel if step < 0 else reversed(sel):
            i = cols.index(c)
            j = i + step
            if 0 <= j < len(cols) and cols[j] not in sel:
                cols[i], cols[j] = cols[j], cols[i]
        if sel:
            ids = {c.id for c in sel}
            self.doc.commit("Move columns")
            self.table.clearSelection()
            S = self.table.selectionModel()
            for i, c in enumerate(self.sheet.columns):
                if c.id in ids:
                    S.select(self.table.model().index(0, i), S.SelectionFlag.Select | S.SelectionFlag.Columns)

    def set_role(self, role):
        sel = self.selected()
        for c in sel:
            c.role = role
        if sel:
            self.doc.commit(f"Set as {role}")

    def mask(self, on):
        rows: dict = {}
        for rng in self.table.selectionModel().selection() if self.sheet else []:
            for c in range(rng.left(), min(rng.right() + 1, len(self.sheet.columns))):
                m = self.table.model()
                rows.setdefault(c, set()).update(m.data_row(r) for r in range(max(rng.top(), NM), min(rng.bottom() + 1, NM + m.shown())))
        if any(rows.values()):
            for c, r in rows.items():
                self.sheet.columns[c].set_mask(r, on)
            self.doc.commit("Mask cells" if on else "Unmask cells")

    def set_formula(self):
        sel = self.selected()
        if not sel:
            return
        if sel[0].owner:
            QMessageBox.information(self, "Ordinate", "This column is a live result, so it cannot have an equation.\n\n"
                                    "To edit it yourself, choose Analysis > Make Result Editable.")
            return
        d = FormulaDialog(self, self.sheet, sel[0])
        if d.exec() and d.formula != sel[0].formula:
            sel[0].formula, sel[0].date = d.formula, ""
            self.doc.commit("Set column values")

    def set_dates(self):
        sel = [c for c in self.selected() if not c.owner]
        if not sel:
            return
        names = list(dates.CONVERSIONS.values())
        name, ok = QInputDialog.getItem(self, "Dates and times", f"What is in column {', '.join(c.name for c in sel)}?", names, editable=False)
        if ok:
            self.convert_dates(list(dates.CONVERSIONS)[names.index(name)])

    def convert_dates(self, how):
        try:
            for c in [c for c in self.selected() if not c.owner]:
                dates.convert(c, how)
        except ValueError as exc:
            self.doc.rollback()
            QMessageBox.warning(self, "Ordinate", str(exc))
            return
        self.doc.commit("Dates and times")

    def show_cell(self, column, row):
        """Select one cell, given the row of the data."""
        m = self.table.model()
        r = row if m.rows is None else int(np.searchsorted(m.rows, row))
        ix = m.index(NM + r, self.sheet.columns.index(column))
        self.table.setCurrentIndex(ix)
        self.table.scrollTo(ix)

    def sort(self, desc):
        sel = self.selected()
        if sel:
            self.sheet.sort_by(sel[0], desc)
            self.doc.commit("Sort sheet")
