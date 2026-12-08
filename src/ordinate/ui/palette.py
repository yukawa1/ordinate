"""Command search: type a few letters to run any menu command or open any window."""
from __future__ import annotations

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QDialog, QFrame, QLineEdit, QListWidget, QListWidgetItem, QVBoxLayout


class CommandPalette(QDialog):
    def __init__(self, parent, commands: list[tuple[str, str, object]]):
        """commands: (text, shortcut, callable)"""
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.commands = commands
        frame = QFrame(objectName="palette")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(frame)
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.edit = QLineEdit(placeholderText="Search commands, graphs and workbooks")
        self.list = QListWidget()
        self.list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        lay.addWidget(self.edit)
        lay.addWidget(self.list)
        self.edit.textChanged.connect(self.filter)
        self.edit.returnPressed.connect(self.run)
        self.edit.installEventFilter(self)
        self.list.itemClicked.connect(lambda *_: self.run())
        self.resize(560, 400)
        self.filter("")
        self.edit.setFocus()

    def filter(self, text):
        words = text.lower().split()
        hits = [c for c in self.commands if all(w in c[0].lower() for w in words)]
        if words:  # commands whose own name starts with the text come first
            hits.sort(key=lambda c: not c[0].split(" › ")[-1].lower().startswith(text.lower()))
        self.list.clear()
        for text_, key, fn in hits:
            it = QListWidgetItem(f"{text_}    {key}" if key else text_)
            it.setData(Qt.ItemDataRole.UserRole, fn)
            self.list.addItem(it)
        self.list.setCurrentRow(0)

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Type.KeyPress and ev.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down) and self.list.count():
            step = 1 if ev.key() == Qt.Key.Key_Down else -1
            self.list.setCurrentRow((self.list.currentRow() + step) % self.list.count())
            return True
        return super().eventFilter(obj, ev)

    def run(self):
        it = self.list.currentItem()
        if it:
            fn = it.data(Qt.ItemDataRole.UserRole)
            self.close()
            fn()
