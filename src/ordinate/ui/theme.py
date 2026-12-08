"""Light and dark look: one set of colours, one style sheet, line icons drawn from small SVGs."""
from __future__ import annotations

import tempfile

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication, QStyleFactory

LIGHT = dict(bg="#F3F4F7", surface="#FFFFFF", hover="#E8EBF0", border="#DDE1E8", text="#1A2230", muted="#647083",
             accent="#2F66E0", on_accent="#FFFFFF", select="#DCE7FD", field="#FFFFFF")
DARK = dict(bg="#14171C", surface="#1B1F26", hover="#2A303A", border="#303742", text="#E5E9F0", muted="#95A0B0",
            accent="#6C9BF7", on_accent="#0E1520", select="#2A3D63", field="#22272F")
C = dict(LIGHT)

ICONS = {
    "import": "M10 3v9m-3.5-3.5L10 12l3.5-3.5M3.5 13.5v3h13v-3",
    "table": "M3 4h14v12H3zM3 8.5h14M8 4v12",
    "fit": "M3 16.5C8 16.5 7.5 5 10 5s2 11.5 7 11.5M4 12h.01M7 9.5h.01M13 7.5h.01M16 13h.01",
    "analysis": "M2.5 10h3l2-5.5 4 11 2.5-5.5h3.5",
    "stats": "M4 16.5v-5m4 5v-9m4 9V4m4 12.5v-7",
    "search": "M9 4a5 5 0 1 0 0 10A5 5 0 1 0 9 4m3.7 8.7L17 17",
    "panel": "M3 4h14v12H3zM3 11.5h14",
    "pan": "M10 2.5v15m-7.5-7.5h15M8 4.5l2-2 2 2m-4 11l2 2 2-2M4.5 8l-2 2 2 2m11-4l2 2-2 2",
    "zoom": "M9 4a5 5 0 1 0 0 10A5 5 0 1 0 9 4m3.7 8.7L17 17M9 7v4M7 9h4",
    "rescale": "M3.5 7.5v-4h4m5 0h4v4m0 5v4h-4m-5 0h-4v-4",
    "copy": "M7 7h9.5v9.5H7zM13 7V3.5H3.5V13H7",
    "export": "M10 12V3m-3.5 3.5L10 3l3.5 3.5M3.5 13.5v3h13v-3",
    "line": "M3 15l4.5-6 4 3L17 4",
    "scatter": "M4.5 14.5h.01M8 9h.01M11.5 12h.01M13 6h.01M16 8.5h.01",
    "line+symbol": "M4 15l4-6 4 3 4.5-7M4 15h.01M8 9h.01M12 12h.01M16.5 5h.01",
    "step": "M3 15h3.5v-4H10V8h3.500V4.500H17",
    "area": "M3 16.5V13l4.500-5 4 3L17 5v11.500zM6 16v-5m4 5v-5.500m4 5.500V8.500",
    "column": "M4.500 16.500v-6h3v6zm6 0v-12h3v12zM3 16.500h14",
    "histogram": "M3 16.500v-3h3.500v3M6.500 16.500V9H10v7.500M10 16.500V5h3.500v11.500M13.500 12H17v4.500H3",
    "box": "M6 7h8v6H6zM6 10h8M10 7V3.500m0 13V13M8 3.500h4m-4 13h4",
    "violin": "M10 2.500C7 7 5.500 8.500 5.500 11.500S8 16 10 17.500c2-1.500 4.500-3 4.500-6S13 7 10 2.500M10 8v5",
    "double_y": "M3.500 3v13.500h13V3M6 13l3.500-5 4.500 2",
    "panels": "M3 3h14v6H3zM3 11h14v6H3zM5 7l3-2 3 1.500L15 5M5 15l3-2 3 1 4-1.500",
    "side": "M2.500 5h6.500v10H2.500zM11 5h6.500v10H11zM4 12l2-3 3 1M12.500 12l2-3 2 1",
    "more": "M4 4h5v5H4zM11 4h5v5h-5zM4 11h5v5H4zM13.500 11v5M11 13.500h5",
    "contour": "M3 3h14v14H3zM10 6.500c-5 0-5 7 0 7s5-7 0-7M10 9h.01",
    "plus": "M10 4.500v11M4.500 10h11",
    "graph": "M3.500 3v13.500H17M6 12.500l3-4 3 2 4-5",
    "note": "M4.500 3h8l3 3v11h-11zM7.500 9h5m-5 3.500h5",
    "select": "M5 3l10.500 6-4.500 1.500-2 4.500z",
    "text": "M4.500 6V4h11v2M10 4v12.500M8 16.500h4",
    "arrow": "M4 16L16 4M9.500 4H16v6.500",
    "segment": "M4 16L16 4",
    "rect": "M3.500 5h13v10h-13z",
    "ellipse": "M10 5c-9.500 0-9.500 10 0 10s9.500-10 0-10",
    "region": "M6.500 3v14M13.500 3v14M6.500 6h7M6.500 14h7M2.500 10h4m7 0h4",
    "reader": "M10 2.500v5m0 5v5M2.500 10h5m5 0h5M10 10h.01",
    "mask": "M4 4h12v12H4zM7.500 7.500l5 5m0-5l-5 5",
    "layers": "M10 3l7 4-7 4-7-4zM3 11l7 4 7-4",
    "single": "M3 4h14v12H3zM3 7h14",
    "tile": "M3 4h6v12H3zM11 4h6v12h-6z",
    "cascade": "M3 3h10v8H3zM13 7h4v9H7v-5",
    "folder": "M2.500 15.500v-11h5l2 2h8v9z",
}
DOTS = {"reader", "fit", "scatter", "line+symbol", "contour"}   # their dots are zero-length strokes


def icon(name: str, color: str | None = None) -> QIcon:
    out = QIcon()
    modes = [(QIcon.Mode.Normal, QIcon.State.Off, color or C["text"]), (QIcon.Mode.Normal, QIcon.State.On, C["accent"]),
             (QIcon.Mode.Disabled, QIcon.State.Off, C["muted"])]
    for mode, state, col in modes:
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20"><path d="{ICONS[name]}" fill="none" stroke="{col}" '
               f'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>')
        if name in DOTS:  # redraw the dots larger
            import re
            for seg in re.findall(r"M([\d.]+) ([\d.]+)h\.01", ICONS[name]):
                svg += f'<circle cx="{seg[0]}" cy="{seg[1]}" r="1.6" fill="{col}"/>'
        pm = QPixmap(60, 60)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        QSvgRenderer(QByteArray((svg + "</svg>").encode())).render(p, QRectF(0, 0, 60, 60))
        p.end()
        out.addPixmap(pm, mode, state)
    return out


_dir = None


def _glyph(name: str, path: str, color: str) -> str:
    """Style sheets only take image files, so write the small arrows and tick to a temporary folder."""
    global _dir
    _dir = _dir or tempfile.TemporaryDirectory(prefix="ordinate-")
    f = f"{_dir.name}/{name}-{color.lstrip('#')}.svg"
    with open(f, "w") as fh:
        fh.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 12 12"><path d="{path}" fill="none" '
                 f'stroke="{color}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>')
    return f.replace("\\", "/")


def qss() -> str:
    down = _glyph("down", "M3 4.500l3 3 3-3", C["muted"])
    up = _glyph("up", "M3 7.500l3-3 3 3", C["muted"])
    left = _glyph("left", "M7.500 3l-3 3 3 3", C["muted"])
    right = _glyph("right", "M4.500 3l3 3-3 3", C["muted"])
    tick = _glyph("tick", "M2.500 6.500l2.500 2.500 4.500-6", C["on_accent"])
    close = _glyph("close", "M3 3l6 6m0-6L3 9", C["muted"])
    return """
* { outline: 0; }
QMainWindow, QDialog, QMessageBox { background: %(bg)s; }
QMainWindow::separator, QSplitter::handle { background: %(border)s; width: 1px; height: 1px; }
QToolBar { background: %(surface)s; border: 0; border-bottom: 1px solid %(border)s; padding: 5px 10px; spacing: 2px; }
QToolBar::separator { background: %(border)s; width: 1px; margin: 5px 8px; }
QToolButton { border: 0; border-radius: 6px; padding: 5px 7px; color: %(text)s; background: transparent; }
QToolButton:hover, QToolButton:open { background: %(hover)s; }
QToolButton:checked { background: %(select)s; color: %(accent)s; }
QToolButton::menu-indicator { image: none; }
QToolButton:focus { border: 1px solid %(accent)s; padding: 4px 6px; }
#search { background: %(bg)s; border: 1px solid %(border)s; color: %(muted)s; padding: 5px 12px; min-width: 190px; text-align: left; }
#search:hover { border-color: %(accent)s; }
QMdiArea { border: 0; }
QMdiSubWindow { background: %(surface)s; color: %(text)s; selection-background-color: %(select)s; selection-color: %(text)s; }
#windowbar { background: %(bg)s; }
#page { background: %(bg)s; }
#graphbar { background: %(surface)s; border-bottom: 1px solid %(border)s; }
QDockWidget { color: %(muted)s; font-weight: 600; }
QDockWidget::title { background: %(surface)s; padding: 9px 12px 7px 12px; }
QTreeWidget, QScrollArea, #inspector, #inspectorstack, #empty { background: %(surface)s; border: 0; }
QTreeWidget { padding: 0 6px; }
QTreeWidget::branch { background: transparent; }
QTreeWidget { show-decoration-selected: 0; }
QTreeWidget::item { padding: 5px 2px; border-radius: 6px; }
QTreeWidget::item:hover { background: %(hover)s; }
QTreeWidget::item:selected { background: %(select)s; color: %(text)s; }
QTabWidget::pane { border: 0; background: %(surface)s; }
QTabBar { background: %(bg)s; qproperty-drawBase: 0; }
QTabBar::tab { background: transparent; color: %(muted)s; padding: 8px 14px; border: 0; border-top: 2px solid transparent; }
QTabBar::tab:hover { color: %(text)s; }
QTabBar::tab:selected { background: %(surface)s; color: %(text)s; }
QTabBar[active="true"]::tab:selected { border-top-color: %(accent)s; }
QTabBar::tab:south { border-top: 0; padding: 6px 12px; }
QTabBar QToolButton { background: %(bg)s; border-radius: 0; padding: 0; }
QTabBar QToolButton::left-arrow { image: url(%(left)s); }
QTabBar QToolButton::right-arrow { image: url(%(right)s); }
QTabBar::close-button { image: url(%(close)s); border-radius: 4px; margin-left: 4px; }
QTabBar::close-button:hover { background: %(hover)s; }
QTableView { background: %(surface)s; gridline-color: %(border)s; border: 0; selection-background-color: %(select)s; selection-color: %(text)s; }
QTableView QLineEdit { border-radius: 0; border: 1px solid %(accent)s; padding: 0 3px; }
QHeaderView { background: %(surface)s; }
QHeaderView::section { background: %(bg)s; color: %(muted)s; border: 0; border-right: 1px solid %(border)s; border-bottom: 1px solid %(border)s; padding: 5px 8px; }
QHeaderView::section:checked { background: %(select)s; color: %(text)s; }
QTableCornerButton::section { background: %(bg)s; border: 0; border-right: 1px solid %(border)s; border-bottom: 1px solid %(border)s; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background: %(field)s; border: 1px solid %(border)s; border-radius: 6px; padding: 4px 8px; min-height: 19px; color: %(text)s; selection-background-color: %(accent)s; selection-color: %(on_accent)s; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: %(accent)s; }
QLineEdit:disabled, QComboBox:disabled, QCheckBox:disabled { color: %(muted)s; }
QComboBox::drop-down { border: 0; width: 22px; }
QComboBox::down-arrow, QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image: url(%(down)s); width: 11px; height: 11px; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image: url(%(up)s); width: 11px; height: 11px; }
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button { border: 0; width: 18px; background: transparent; }
QComboBox QAbstractItemView, QMenu { background: %(surface)s; color: %(text)s; border: 1px solid %(border)s; selection-background-color: %(select)s; selection-color: %(text)s; padding: 4px; }
QMenu::item { padding: 6px 26px 6px 14px; border-radius: 5px; }
QMenu::item:selected { background: %(select)s; }
QMenu::item:disabled { color: %(muted)s; }
QMenu::separator { height: 1px; background: %(border)s; margin: 4px 8px; }
QMenuBar { background: %(surface)s; color: %(text)s; }
QMenuBar::item { padding: 5px 9px; border-radius: 5px; background: transparent; }
QMenuBar::item:selected { background: %(hover)s; }
QPushButton { background: %(field)s; border: 1px solid %(border)s; border-radius: 6px; padding: 6px 14px; color: %(text)s; }
QPushButton:hover { background: %(hover)s; }
QPushButton:focus { border-color: %(accent)s; }
QPushButton:default, #primary { background: %(accent)s; border-color: %(accent)s; color: %(on_accent)s; font-weight: 600; }
QPushButton:disabled { background: transparent; border-color: %(border)s; color: %(muted)s; }
QCheckBox { spacing: 8px; }
QCheckBox::indicator, QListView::indicator, QTableView::indicator, QTreeView::indicator { width: 15px; height: 15px; border: 1px solid %(muted)s; border-radius: 4px; background: %(field)s; }
QCheckBox::indicator:checked, QListView::indicator:checked, QTableView::indicator:checked, QTreeView::indicator:checked { background: %(accent)s; border-color: %(accent)s; image: url(%(tick)s); }
QCheckBox:focus { color: %(accent)s; }
#regionbar { background: %(surface)s; border-top: 1px solid %(border)s; }
#step:checked { background: %(select)s; border-color: %(accent)s; font-weight: 600; }
#section { font-weight: 600; padding: 9px 4px; border-radius: 0; border-top: 1px solid %(border)s; text-align: left; }
#section:checked { background: transparent; color: %(text)s; }
#section:hover { background: %(hover)s; }
#equation { border: 1px solid %(border)s; border-radius: 8px; background: %(field)s; padding: 8px; }
#equation:focus { border-color: %(accent)s; }
#key { padding: 5px 4px; }
#muted { color: %(muted)s; }
#headline { font-size: 19px; font-weight: 600; }
#gallery { border: 1px solid %(border)s; border-radius: 10px; padding: 8px 6px 6px 6px; min-width: 108px; }
#gallery:disabled { color: %(muted)s; border-color: transparent; }
QToolButton#newgraph { background: %(accent)s; color: %(on_accent)s; font-weight: 600; padding: 5px 12px; }
#gallery:hover { border-color: %(accent)s; background: %(hover)s; }
QPlainTextEdit, QTextEdit { background: %(surface)s; border: 0; padding: 6px; selection-background-color: %(select)s; selection-color: %(text)s; }
QStatusBar { background: %(surface)s; color: %(muted)s; border-top: 1px solid %(border)s; }
QStatusBar::item { border: 0; }
QScrollBar:vertical { background: transparent; width: 10px; } QScrollBar:horizontal { background: transparent; height: 10px; }
QScrollBar::handle { background: %(border)s; border-radius: 3px; margin: 2px; min-height: 28px; min-width: 28px; }
QScrollBar::handle:hover { background: %(muted)s; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; } QScrollBar::add-page, QScrollBar::sub-page { background: none; }
#palette { background: %(surface)s; border: 1px solid %(border)s; border-radius: 12px; }
#palette QLineEdit { border: 0; border-bottom: 1px solid %(border)s; border-radius: 0; background: transparent; font-size: 16px; padding: 12px 14px; }
#palette QListWidget { background: transparent; border: 0; padding: 6px; }
#palette QListWidget::item { padding: 8px 10px; border-radius: 6px; }
#palette QListWidget::item:selected { background: %(select)s; color: %(text)s; }
QToolTip { background: %(surface)s; color: %(text)s; border: 1px solid %(border)s; padding: 4px; }
""" % {**C, "down": down, "up": up, "tick": tick, "left": left, "right": right, "close": close}


def apply(app: QApplication, dark: bool | None = None) -> None:
    if dark is None:
        dark = app.styleHints().colorScheme() == Qt.ColorScheme.Dark
    if app.property("ordinate_dark") == dark:
        return
    app.setProperty("ordinate_dark", dark)
    C.update(DARK if dark else LIGHT)
    R = QPalette.ColorRole
    pal = QPalette()
    for role, key in ((R.Window, "bg"), (R.WindowText, "text"), (R.Base, "surface"), (R.AlternateBase, "bg"), (R.Text, "text"),
                      (R.Button, "field"), (R.ButtonText, "text"), (R.Highlight, "accent"), (R.HighlightedText, "on_accent"),
                      (R.PlaceholderText, "muted"), (R.ToolTipBase, "surface"), (R.ToolTipText, "text"), (R.Mid, "border"),
                      (R.Link, "accent"), (R.Accent, "accent")):
        pal.setColor(role, QColor(C[key]))
    for role in (R.WindowText, R.Text, R.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, QColor(C["muted"]))
    if app.style().objectName().lower() != "fusion":
        app.setStyle(QStyleFactory.create("Fusion"))
    app.setPalette(pal)
    app.setStyleSheet(qss())
