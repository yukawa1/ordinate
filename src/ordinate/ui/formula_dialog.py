"""Equation editor for a column, with a live preview."""
from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase, QKeySequence, QShortcut
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QPlainTextEdit, QPushButton,
                               QTableWidget, QTableWidgetItem, QTreeWidget, QTreeWidgetItem, QVBoxLayout)

from ..core.formula import FUNCTIONS
from ..core.model import Sheet

GROUPS = {
    "Basic": ["sqrt", "abs", "exp", "ln", "log10", "log2", "round", "floor", "ceil", "sign", "mod"],
    "Trigonometry (radians)": ["sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh"],
    "Whole column": ["mean", "median", "std", "min", "max", "sum", "cumsum", "diff"],
    "Conditions": ["where", "minimum", "maximum"],
    "Special": ["erf", "erfc", "gamma"],
}
TEMPLATES = {"where": "where(|condition, yes, no)", "atan2": "atan2(|y, x)", "mod": "mod(|x, n)",
             "minimum": "minimum(|a, b)", "maximum": "maximum(|a, b)"}
KEYS = [("+", " + "), ("−", " - "), ("×", "*"), ("÷", "/"), ("xʸ", "^"), ("(", "("), (")", ")"), ("π", "pi"), ("Row", "i")]
ROWS = 12


class FormulaDialog(QDialog):
    def __init__(self, parent, sheet: Sheet, col):
        super().__init__(parent)
        self.sheet, self.col = sheet, col
        self.setWindowTitle(f"Equation for column {col.name}")
        self.resize(860, 560)
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        mono.setPointSize(17)

        self.edit = QPlainTextEdit(objectName="equation", placeholderText="Type an equation, e.g.  ln(B) / 2")
        self.edit.setFont(mono)
        self.edit.setTabChangesFocus(True)
        self.edit.setPlainText(col.formula)
        self.status = QLabel(wordWrap=True)
        keys = QHBoxLayout()
        keys.setSpacing(4)
        for text, insert in KEYS:
            b = QPushButton(text, autoDefault=False, focusPolicy=Qt.FocusPolicy.NoFocus)
            b.setMinimumWidth(0)
            b.setObjectName("key")
            b.clicked.connect(lambda _=0, s=insert: self.insert(s))
            keys.addWidget(b)

        self.pick = QTreeWidget(headerHidden=True, rootIsDecorated=False, indentation=12)
        top = QTreeWidgetItem(self.pick, ["Columns"])
        for c in sheet.columns:
            if c is not col:
                it = QTreeWidgetItem(top, [f"{c.name}   {c.axis_label}" if c.long_name else c.name])
                it.setData(0, Qt.ItemDataRole.UserRole, c.name)
        for g, names in GROUPS.items():
            top = QTreeWidgetItem(self.pick, [g])
            for n in names:
                QTreeWidgetItem(top, [n]).setData(0, Qt.ItemDataRole.UserRole, TEMPLATES.get(n, f"{n}(|)"))
        self.pick.expandAll()
        self.pick.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.pick.setToolTip("Click to insert")
        self.pick.itemClicked.connect(self._picked)

        self.table = QTableWidget(ROWS, 0)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.ok = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.ok.setText("Apply")
        if col.formula:
            clear = self.buttons.addButton("Remove equation", QDialogButtonBox.ButtonRole.ResetRole)
            clear.clicked.connect(lambda: (self.edit.clear(), self.accept()))
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        key = QKeySequence("Ctrl+Return")
        QShortcut(key, self, lambda: self.ok.isEnabled() and self.accept())
        self.ok.setToolTip(key.toString(QKeySequence.SequenceFormat.NativeText))

        left = QVBoxLayout()
        left.setSpacing(9)
        left.addWidget(QLabel(f"{col.name} =", objectName="headline"))
        left.addWidget(self.edit, 2)
        left.addLayout(keys)
        left.addWidget(self.status)
        left.addWidget(QLabel("Preview", objectName="muted"))
        left.addWidget(self.table, 3)
        right = QVBoxLayout()
        right.addWidget(QLabel("Click to insert", objectName="muted"))
        right.addWidget(self.pick)
        grid = QGridLayout(self)
        grid.setContentsMargins(18, 16, 18, 16)
        grid.setHorizontalSpacing(16)
        grid.addLayout(left, 0, 0)
        grid.addLayout(right, 0, 1)
        grid.addWidget(self.buttons, 1, 0, 1, 2)
        grid.setColumnStretch(0, 5)
        grid.setColumnStretch(1, 2)
        self.edit.textChanged.connect(self.preview)
        self.preview()
        self.edit.setFocus()

    @property
    def formula(self) -> str:
        return " ".join(self.edit.toPlainText().split())

    def insert(self, text):
        """Insert at the cursor, or around the selection; | marks where the cursor goes."""
        cur = self.edit.textCursor()
        chosen = cur.selectedText() if "|" in text else ""
        before, _, after = text.partition("|")
        cur.insertText(before + chosen + after)
        if "|" in text and not chosen:
            cur.setPosition(cur.position() - len(after))
        self.edit.setTextCursor(cur)
        self.edit.setFocus()

    def _picked(self, it):
        text = it.data(0, Qt.ItemDataRole.UserRole)
        if text:
            self.insert(text)
        else:
            it.setExpanded(not it.isExpanded())

    def preview(self):
        # Recalculate a copy: arrays are replaced, never changed in place, so the sheet is untouched.
        trial = Sheet(columns=[replace(c) for c in self.sheet.columns])
        col = trial.columns[self.sheet.columns.index(self.col)]
        col.formula = self.formula
        trial.recalculate()
        error = col.error
        self.ok.setEnabled(not error)
        if error:
            msg = f"Not valid yet: {error}"
        elif not self.formula:
            msg = "Use column letters and i for the row number."
        else:
            msg = f"Valid. Fills {len(col.values)} rows."
        self.status.setText(msg)
        self.status.setStyleSheet("color: #E5484D;" if error else "")
        others = [c for c in trial.columns if c is not col][:3]
        shown = [*others, col]
        self.table.setColumnCount(len(shown))
        self.table.setHorizontalHeaderLabels([c.name for c in others] + [f"{col.name}  (result)"])
        for j, c in enumerate(shown):
            blank = c is col and (error or not self.formula)
            for i in range(ROWS):
                it = QTableWidgetItem("" if blank else c.text(i, False))
                it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(i, j, it)


assert all(n in FUNCTIONS for g in GROUPS.values() for n in g)
