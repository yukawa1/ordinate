"""Keeps a copy of unsaved work, and offers it after a crash."""
from __future__ import annotations

import glob
import json
import os
import threading
import time

from PySide6.QtCore import QLockFile, QObject, QTimer
from PySide6.QtWidgets import QMessageBox

from ..core.model import Project, new_id

SECONDS = 30


class Recovery(QObject):
    """One per running program. The lock file tells a crashed copy from one that is still running."""

    def __init__(self, window, folder: str, seconds=SECONDS):
        super().__init__(window)
        self.window, self.doc, self.folder = window, window.doc, folder
        os.makedirs(folder, exist_ok=True)
        self.base = os.path.join(folder, new_id())
        self.lock = self._lock(self.base)
        self.lock.tryLock(0)
        self.last, self.thread, self.problem, self.told = None, None, "", False
        self.timer = QTimer(self, interval=seconds * 1000)
        self.timer.timeout.connect(self.tick)
        self.timer.start()
        self.doc.changed.connect(lambda: None if self.doc.dirty else self.clear())

    @staticmethod
    def _lock(base):
        lock = QLockFile(base + ".lock")
        lock.setStaleLockTime(0)  # only a dead process makes a lock stale, never age
        return lock

    # -- saving -------------------------------------------------------------------
    def tick(self):
        self.window.flush_notes()
        if not self.doc.dirty or self.doc._state is self.last or (self.thread and self.thread.is_alive()):
            return
        if self.problem and not self.told:
            self.told = True
            self.window.statusBar().showMessage(f"Automatic backup failed: {self.problem}", 20000)
        self.last = self.doc._state
        # A snapshot is never changed, so another thread can write it while the user goes on working.
        self.thread = threading.Thread(target=self._write, args=(self.last, self.doc.path), daemon=True)
        self.thread.start()

    def _write(self, state, path):
        try:
            Project.write(*state, self.base + ".ordx")
            with open(self.base + ".json", "w", encoding="utf-8") as fh:
                json.dump({"path": path, "time": time.time()}, fh)
            self.problem = ""
        except Exception as exc:
            self.problem, self.last = str(exc), None

    def wait(self):
        if self.thread:
            self.thread.join()

    def clear(self):
        """Nothing is unsaved any more."""
        if self.last is not None or self.thread:
            self.wait()
            self.thread, self.last = None, None
            self._delete(self.base)

    @staticmethod
    def _delete(base):
        for ext in (".ordx", ".json"):
            if os.path.exists(base + ext):
                os.remove(base + ext)

    def finish(self):
        self.timer.stop()
        self.clear()
        self.lock.unlock()

    # -- recovering ---------------------------------------------------------------
    def orphans(self) -> list:
        """[(time, base path, original path or None, lock), ...] left by programs that died, newest first."""
        for f in glob.glob(os.path.join(self.folder, "*.tmp")):  # half-written copies
            if time.time() - os.path.getmtime(f) > 86400:
                os.remove(f)
        out = []
        for f in glob.glob(os.path.join(self.folder, "*.ordx")):
            base = f[:-5]
            lock = self._lock(base)
            if base == self.base or not lock.tryLock(0):
                continue
            path = None
            try:
                with open(base + ".json", encoding="utf-8") as fh:
                    path = json.load(fh).get("path")
            except (OSError, ValueError, AttributeError):
                pass
            out.append((os.path.getmtime(f), base, path, lock))
        return sorted(out, key=lambda o: -o[0])

    def offer(self):
        for when, base, path, lock in self.orphans():
            name = os.path.basename(path) if path else "Untitled"
            stamp = time.strftime("%d %B, %H:%M", time.localtime(when))
            answer = self.ask(name, stamp)
            if answer == "delete":
                self._delete(base)
            elif answer == "recover":
                try:
                    project = Project.load(base + ".ordx")
                except (ValueError, OSError) as exc:
                    QMessageBox.warning(self.window, "Ordinate", f"The backup could not be opened.\n{exc}\n\nIt was kept at {base}.ordx")
                    lock.unlock()
                    continue
                self.window.show_project(project, path, dirty=True)
                self.tick()
                self.wait()
                if os.path.exists(self.base + ".ordx"):  # safely held by this program now
                    self._delete(base)
                lock.unlock()
                return
            lock.unlock()

    def ask(self, name, stamp) -> str:
        box = QMessageBox(QMessageBox.Icon.Question, "Ordinate", "Ordinate closed unexpectedly", parent=self.window)
        box.setInformativeText(f"There is a backup of “{name}” with unsaved changes from {stamp}.")
        R = QMessageBox.ButtonRole
        yes = box.addButton("Recover", R.AcceptRole)
        no = box.addButton("Delete backup", R.DestructiveRole)
        box.addButton("Decide later", R.RejectRole)
        box.setDefaultButton(yes)
        box.exec()
        return {yes: "recover", no: "delete"}.get(box.clickedButton(), "later")
