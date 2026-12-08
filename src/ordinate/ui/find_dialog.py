"""Find and replace in a worksheet. Stays open while you work."""
from __future__ import annotations

from PySide6.QtWidgets import QCheckBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout

from ..core import worksheet


class FindDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window_, self.at = window, None      # at: (column id, row) found last
        self.setWindowTitle("Find and replace")
        self.resize(440, 220)
        self.what, self.new = QLineEdit(), QLineEdit(placeholderText="Nothing: clears the cell")
        self.whole, self.case, self.only = QCheckBox("Whole cell"), QCheckBox("Match case"), QCheckBox("Only in the selected columns")
        f = QFormLayout()
        f.addRow("Find", self.what)
        f.addRow("Replace with", self.new)
        lay = QVBoxLayout(self)
        lay.addLayout(f)
        row = QHBoxLayout()
        for w in (self.whole, self.case, self.only):
            row.addWidget(w)
        row.addStretch()
        lay.addLayout(row)
        self.note = QLabel(objectName="muted", wordWrap=True)
        lay.addWidget(self.note)
        row = QHBoxLayout()
        row.addStretch()
        self.buttons = []
        for text, fn in (("Replace all", self.replace_all), ("Replace", self.replace), ("Find next", self.find_next)):
            b = QPushButton(text, autoDefault=False)
            b.clicked.connect(lambda _=False, fn=fn: window._guard(fn))
            row.addWidget(b)
            self.buttons.append(b)
        self.buttons[-1].setDefault(True)
        lay.addLayout(row)
        self.only.toggled.connect(self._remember)
        self._cols = []

    def _remember(self, on):
        """Finding moves the selection, so keep the columns that were selected when this was ticked."""
        v = self.window_.view
        self._cols = [c.id for c in v.selected()] if on and hasattr(v, "selected") else []

    def _hits(self) -> list:
        v = self.window_._book_view()
        s = v.sheet
        cols = [c for c in s.columns if not self.only.isChecked() or c.id in self._cols]
        if self.what.text() == "" and not self.whole.isChecked():
            raise ValueError("Type what to find. To find blank cells, tick Whole cell and leave Find empty.")
        return worksheet.find(s, self.what.text(), cols, self.whole.isChecked(), self.case.isChecked())

    @staticmethod
    def _locked(c):
        return bool(c.formula or c.owner)

    def find_next(self):
        v = self.window_._book_view()
        order = {c.id: i for i, c in enumerate(v.sheet.columns)}
        cells = sorted((order[c.id], r, c) for c, hits in self._hits() for r in hits)
        if not cells:
            self.at = None
            self.note.setText("Not found")
            return
        k = 0
        if self.at and self.at[0] in order:
            now = (order[self.at[0]], self.at[1])
            k = next((i for i, (a, b, _) in enumerate(cells) if (a, b) > now), 0)
        _, r, c = cells[k]
        self.at = (c.id, r)
        v.show_cell(c, r)
        self.note.setText(f"{k + 1} of {len(cells)}")

    def replace(self):
        """Replace what was found last, then go to the next."""
        here = next((c for c, hits in self._hits() if self.at and c.id == self.at[0] and self.at[1] in hits), None)
        if here is not None:
            if self._locked(here):
                raise ValueError("This cell is calculated, so it cannot be changed")
            here.set_cells({self.at[1]: self._new(here, self.at[1])})
            self.window_.doc.commit("Replace")
        self.find_next()

    def _new(self, c, r):
        return worksheet.replaced(c.text(r, True), self.what.text(), self.new.text(), self.whole.isChecked(), self.case.isChecked())

    def replace_all(self):
        n = skipped = 0
        for c, hits in self._hits():
            if self._locked(c):
                skipped += len(hits)
            else:
                c.set_cells({r: self._new(c, r) for r in hits})
                n += len(hits)
        if n:
            self.window_.doc.commit("Replace all")
        self.note.setText(f"Replaced {n} cell{'' if n == 1 else 's'}" + (f". {skipped} calculated cells were left alone." if skipped else ""))
