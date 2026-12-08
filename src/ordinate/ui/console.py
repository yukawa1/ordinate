"""Python console. Runs only what the user types or the script they choose."""
from __future__ import annotations

import code
import contextlib
import io

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QLineEdit, QPlainTextEdit, QVBoxLayout, QWidget


class Console(QWidget):
    def __init__(self, doc):
        super().__init__()
        self.doc, self.history, self.pos = doc, [], 0
        self.interp = code.InteractiveInterpreter({"np": np, "doc": doc})
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self.out = QPlainTextEdit(readOnly=True, maximumBlockCount=5000)
        self.out.setFont(mono)
        self.line = QLineEdit(placeholderText="Python, e.g.  project.books[0].sheets[0].column('B').values.mean()")
        self.line.setFont(mono)
        self.line.returnPressed.connect(self._enter)
        self.line.installEventFilter(self)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.out)
        lay.addWidget(self.line)

    def eventFilter(self, obj, ev):
        if ev.type() == ev.Type.KeyPress and ev.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down) and self.history:
            self.pos = min(max(self.pos + (-1 if ev.key() == Qt.Key.Key_Up else 1), 0), len(self.history))
            self.line.setText(self.history[self.pos] if self.pos < len(self.history) else "")
            return True
        return super().eventFilter(obj, ev)

    def _enter(self):
        src = self.line.text()
        self.line.clear()
        if src.strip():
            self.history.append(src)
            self.pos = len(self.history)
            self.run(src, "single", f">>> {src}")

    def run(self, src, mode="exec", echo=""):
        if echo:
            self.out.appendPlainText(echo)
        # Undo replaces the project object, so bind it fresh each time.
        self.interp.locals["project"] = self.doc.project
        before = self.doc.project.snapshot()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                compiled = code.compile_command(src, "<console>", mode) if mode == "single" else compile(src, "<script>", mode)
                if compiled is None:
                    print("Incomplete statement. Use Tools > Run Python script for longer code.")
                else:
                    self.interp.runcode(compiled)
            except (SyntaxError, ValueError, OverflowError):
                self.interp.showsyntaxerror()
            except SystemExit:
                print("exit() is ignored here")
        if buf.getvalue():
            self.out.appendPlainText(buf.getvalue().rstrip())
        meta, arrays = self.doc.project.snapshot()
        if meta != before[0] or any(arrays[k] is not before[1].get(k) for k in arrays):
            self.doc.commit("Python")
