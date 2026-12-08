"""The open project, with snapshot undo. Column arrays are shared between snapshots."""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from ..core.model import Project

LIMIT = 100


class Document(QObject):
    changed = Signal()
    logged = Signal(str)

    def __init__(self):
        super().__init__()
        self.reset(Project())

    def reset(self, project: Project, path: str | None = None, dirty=False):
        self.project, self.path = project, path
        self._undo, self._redo = [], []
        self._state = project.snapshot()
        self._saved = None if dirty else self._state
        self.changed.emit()

    @property
    def dirty(self) -> bool:
        return self._state is not self._saved

    def commit(self, label: str):
        """Call after changing self.project. Recalculates formulas and records an undo step."""
        self.project.recalculate()
        self._undo = [*self._undo, (label, self._state)][-LIMIT:]
        self._redo = []
        self._state = self.project.snapshot()
        self.changed.emit()

    def rollback(self):
        self.project = Project.restore(*self._state)
        self.changed.emit()

    def _swap(self, src, dst):
        if src:
            label, state = src.pop()
            dst.append((label, self._state))
            self._state = state
            self.project = Project.restore(*state)
            self.changed.emit()

    def undo(self):
        self._swap(self._undo, self._redo)

    def redo(self):
        self._swap(self._redo, self._undo)

    @property
    def undo_label(self):
        return self._undo[-1][0] if self._undo else ""

    @property
    def redo_label(self):
        return self._redo[-1][0] if self._redo else ""

    def save(self, path: str):
        self.project.save(path)
        self.path = path
        self._saved = self._state
        self.changed.emit()
