import sys


def main():
    from PySide6.QtCore import QEvent, QLocale
    from PySide6.QtWidgets import QApplication

    from ordinate.ui.main_window import MainWindow

    class App(QApplication):
        window = None

        def event(self, ev):  # macOS: file opened from Finder
            if ev.type() == QEvent.Type.FileOpen and self.window:
                self.window._guard(lambda: self.window.open_path(ev.file()))
                return True
            return super().event(ev)

    QLocale.setDefault(QLocale.c())  # decimal points everywhere, as in the data
    app = App(sys.argv)
    app.setApplicationName("Ordinate")
    app.setApplicationDisplayName("Ordinate")
    app.setDesktopFileName("ordinate")
    win = app.window = MainWindow()
    win.show()
    if "--smoke-test" not in sys.argv:
        win.start_recovery()
    for path in app.arguments()[1:]:
        if not path.startswith("-"):
            win._guard(lambda: win.open_path(path))
    if "--smoke-test" in sys.argv:  # used by the packaging scripts
        from PySide6.QtCore import QTimer
        import os, tempfile
        sheet = win.doc.project.books[0].sheets[0]
        sheet.columns[0].set_cells({i: str(i) for i in range(9)})
        sheet.columns[1].set_cells({i: str(i * i) for i in range(9)})
        win.doc.commit("test")
        view = win.plot("scatter")
        for ext in ("png", "pdf", "svg"):
            view.export(os.path.join(tempfile.mkdtemp(), f"t.{ext}"))
        sheet.add([i % 3 for i in range(9)], "Z")  # 3D needs extra files in the package
        win.doc.commit("test")
        win.show_item(win.doc.project.books[0].id)
        assert win.plot("scatter3d").axes
        print("smoke test passed", flush=True)
        QTimer.singleShot(500, lambda: os._exit(0))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
