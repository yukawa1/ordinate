import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QMessageBox

from ordinate.core import analysis
from ordinate.ui import main_window as mw
from ordinate.ui.fit_dialog import CUSTOM, FitDialog


@pytest.fixture(scope="session")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app, monkeypatch):
    def no_box(*a):
        raise AssertionError(f"message box: {a[2]}")
    monkeypatch.setattr(QMessageBox, "warning", no_box)
    w = mw.MainWindow()
    w.show()
    s = w.doc.project.books[0].sheets[0]
    x = np.linspace(0, 10, 101)
    s.columns[0].values = x
    s.columns[1].values = 2 + 8 * np.exp(-((x - 5) ** 2)) + np.random.default_rng(0).normal(0, .1, 101)
    s.add(np.cos(x))
    w.doc.commit("data")
    yield w
    w.doc._saved = w.doc._state
    w.close()
    w.deleteLater()
    app.processEvents()


def test_edit_undo_redo_formula(win):
    m = win.view.table.model()
    m.setData(m.index(4, 1), "99")
    assert win.view.sheet.columns[1].values[0] == 99
    m.setData(m.index(3, 2), "col(B)*2")
    assert win.view.sheet.columns[2].values[0] == 198
    assert not m.flags(m.index(5, 2)) & Qt.ItemFlag.ItemIsEditable
    win.doc.undo()
    win.doc.undo()
    assert win.view.sheet.columns[1].values[0] != 99
    win.doc.redo()
    assert m.data(m.index(4, 1)) == "99"


def test_copy_paste(win):
    t = win.view.table
    t.setCurrentIndex(t.model().index(4, 2))
    QGuiApplication.clipboard().setText("1\t2\n3\tx\n")
    t.paste()
    c = win.view.sheet.columns
    assert len(c) == 4 and c[2].values[1] == 3 and list(c[3].values) == ["2", "x"]
    t.selectColumn(3)
    t.copy()
    assert QGuiApplication.clipboard().text().split("\n")[:2] == ["2", "x"]


@pytest.mark.parametrize("p", [p for p in mw.PLOTS if p and p[1] != "contour"])
def test_plots(win, p):
    v = win.plot(p[1], p[2])
    assert v.axes
    win.doc.undo()
    assert v.item_id not in win.windows
    win.doc.redo()
    assert win.show_item(v.item_id).axes


def test_contour(win):
    s = win.view.sheet
    s.columns[2].role = "Z"
    assert win.plot("contour").axes


@pytest.mark.parametrize("from_graph", [True, False])
@pytest.mark.parametrize("op", analysis.OPS, ids=lambda o: o.name)
def test_ops(win, monkeypatch, op, from_graph):
    monkeypatch.setattr(mw, "ask_params", lambda _, o: {q.name: q.default for q in o.params})
    if from_graph:
        win.plot("line")
    win.run_op(op)
    assert len(win.doc.project.books[0].sheets) == 2 and win.view.axes


def test_fit_from_graph(win, monkeypatch):
    def fake(d):
        d.kind.setCurrentText("Gaussian")
        assert not d.ok.isEnabled()
        d.run()
        assert d.ok.isEnabled()
        return 1
    monkeypatch.setattr(FitDialog, "exec", fake)
    g = win.plot("scatter").graph.id
    win.fit()
    graph = win.doc.project.item(g)
    assert [p.kind for p in graph.layers[0].plots] == ["scatter", "scatter", "band", "line"]
    par = next(s for s in win.doc.project.books[0].sheets if s.name.startswith("Fit parameters"))
    assert par.columns[1].values[1] == pytest.approx(5, abs=.02)
    assert "R-square" in win.log.toPlainText()
    win.doc.undo()
    assert len(win.doc.project.books[0].sheets) == 1 and not win.doc.project.notes


def test_fit_dialog_survives_bad_input(app):
    x = np.linspace(-5, 5, 40)
    d = FitDialog(None, x, x**2)
    for i in range(d.kind.count()):
        if d.kind.itemText(i):
            d.kind.setCurrentIndex(i)
            d.run()
    d.kind.setCurrentText(CUSTOM)
    for expr in ("", "a*(", "a*x^2 + b", "sin(a,b,c,d)", "import os"):
        d.expr.setText(expr)
        d.choose()
        d.run()
    d.expr.setText("a*x^2 + b")
    d.choose()
    d.run()
    assert d.result.values == pytest.approx([1, 0], abs=1e-6)
    d.table.item(0, 1).setText("abc")
    d.run()
    assert d.result is None and not d.ok.isEnabled()
    d.lo.setText("50")
    d.draw()


def test_stats(win):
    win.view.table.selectColumn(1)
    sm = win.view.table.selectionModel()
    sm.select(win.view.table.model().index(0, 2), sm.SelectionFlag.Select | sm.SelectionFlag.Columns)
    for name, f in analysis.STATS.items():
        if f:
            win.run_stat(name, f)


def test_inspector(win):
    win.plot("line")
    i = win.inspector
    i._set(lambda: i.plot, "line_width", 4.0)
    i._set(lambda: i.layer.x, "scale", "log")
    assert win.view.axes[0].get_xscale() == "log"
    win.doc.undo()
    assert i.layer.x.scale == "linear" and i.plot.line_width == 4
    i._remove()
    i._remove()
    assert i.plot is None


def test_zoom_is_saved(win):
    v = win.plot("line")
    v.toolbar.zoom()
    v.axes[0].set_xlim(2, 4)
    v.keep_limits()
    assert (v.graph.layers[0].x.min, v.graph.layers[0].x.max) == (2, 4)
    v.rescale()
    assert v.graph.layers[0].x.min is None


def test_save_reopen(win, tmp_path):
    win.plot("line")
    f = str(tmp_path / "p.ordx")
    assert win._save(f) and not win.doc.dirty
    win.new_project()
    win.load(f)
    assert len(win.windows) == 2 and not win.doc.dirty


def test_import_replaces_blank_book_and_close_reopen_window(win, tmp_path, app):
    win.new_project()
    (tmp_path / "d.csv").write_text("a,b\n1,2\n3,4\n")
    win.import_path(str(tmp_path / "d.csv"))
    assert [b.name for b in win.doc.project.books] == ["d"]
    iid = win.view.item_id
    win.space.remove(win.view)
    app.processEvents()
    assert iid not in win.windows
    assert win.show_item(iid) is not None


def test_console(win):
    win.console.run("project.books[0].sheets[0].columns[0].values = np.arange(3.)")
    assert win.doc.undo_label == "Python"
    win.console.run("1/0")
    assert "ZeroDivisionError" in win.console.out.toPlainText()
    win.console.run("print(6*7)", "single")
    assert "42" in win.console.out.toPlainText()


def test_focus_and_tabs_choose_the_active_view(win, app):
    g = win.plot("line")
    assert win.view is g
    book = win.windows[win.doc.project.books[0].id]
    win.space.activate(book)
    assert win.view is book
    win.space.tabs.setCurrentIndex(1)
    assert win.view is g
    win.doc.undo()
    assert win.view is book and win.space.stack.currentIndex() == 1


def test_note_edit_closing_and_undo(win):
    win.new_note()
    win.view.setPlainText("hi")
    win.space.remove(win.view)
    assert win.doc.project.notes[0].text == "hi"
    win.doc.undo()
    win.doc.undo()
    assert not win.doc.project.notes


def test_command_search(win):
    from ordinate.ui.palette import CommandPalette
    d = CommandPalette(win, win.commands())
    d.edit.setText("new work")
    assert "New Workbook" in d.list.item(0).text()
    d.run()
    assert len(win.doc.project.books) == 2


def test_click_curve_selects_it(win):
    from matplotlib.backend_bases import MouseEvent
    v = win.plot("scatter")
    target = v.graph.layers[0].plots[1]
    line = next(a for a in v.axes[0].lines if a.get_gid() == target.id)
    px = v.axes[0].transData.transform(line.get_xydata()[30])
    v._pressed(MouseEvent("button_press_event", v.canvas, *px, button=1))
    assert win.inspector.plot_id == target.id


@pytest.mark.parametrize("dark", [True, False])
def test_themes(win, app, dark):
    from ordinate.ui import theme
    theme.apply(app, dark)
    for name in theme.ICONS:
        assert not theme.icon(name).isNull()


def test_equation_editor(win, monkeypatch):
    from ordinate.ui.formula_dialog import FormulaDialog
    v = win.view
    v.table.selectColumn(2)
    before = v.sheet.columns[2].values

    def fake(d):
        for bad in ("A*(", "Q+1", "C+1", "open(1)", "sqrt()"):
            d.edit.setPlainText(bad)
            assert not d.ok.isEnabled(), bad
        assert v.sheet.columns[2].values is before
        d.edit.setPlainText("")
        d.insert("sqrt(|)")
        d.insert("A")
        assert d.formula == "sqrt(A)"
        d.edit.selectAll()
        d.insert("exp(|)")
        assert d.formula == "exp(sqrt(A))" and d.ok.isEnabled()
        d.edit.setPlainText("A*2\n + 1")
        assert d.ok.isEnabled() and d.table.item(1, 2).text() == "1.2"
        return 1
    monkeypatch.setattr(FormulaDialog, "exec", fake)
    v.set_formula()
    assert v.sheet.columns[2].values[0] == 1 and v.sheet.columns[2].formula == "A*2 + 1"
    win.doc.undo()
    assert v.sheet.columns[2].values[0] == before[0]


def mouse(v, kind, x, y, button=1, dbl=False):
    from matplotlib.backend_bases import MouseEvent
    e = MouseEvent(f"{'motion_notify' if kind == 'moved' else 'button_press'}_event", v.canvas, x, y, button=button, dblclick=dbl)
    getattr(v, f"_{kind}")(e)


def drag(v, a, b):
    mouse(v, "pressed", *a)
    mouse(v, "moved", *((np.array(a) + b) / 2))
    mouse(v, "moved", *b)
    v.canvas.repaint()
    mouse(v, "released", *b)


def mid(box):
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def test_one_window_fills_the_space(win, app):
    book = win.view
    g = win.plot("line")
    app.processEvents()
    sub = win.space._subs[g.item_id]
    assert sub.isMaximized() and g.width() > win.space.width() * .95
    win.space.tile()
    app.processEvents()
    assert not sub.isMaximized() and g.width() < win.space.width() * .6
    win.space.activate(book)
    win.space.maximize()
    app.processEvents()
    assert win.view is book and win.space._subs[book.item_id].isMaximized()
    for v in list(win.space.views()):
        win.space.remove(v)
    assert win.view is None and win.space.stack.currentIndex() == 0
    assert win.show_item(g.item_id).axes


def test_window_close_button_keeps_the_item(win, app):
    g = win.plot("line")
    iid = g.item_id
    win.space._subs[iid].close()
    for _ in range(3):
        app.processEvents()
    assert iid not in win.windows and win.doc.project.item(iid) and win.view is not None


@pytest.mark.parametrize("layout", ["single", "double_y", "panels"])
@pytest.mark.parametrize("kind", ["legend", "xlabel", "ylabel", "layer"])
def test_drag_goes_where_dropped(win, app, kind, layout):
    v = win.plot("line", layout)
    app.processEvents()
    key = (kind, v.graph.layers[0].id if layout != "panels" or kind != "xlabel" else v.graph.layers[-1].id)
    if kind == "layer":
        v.select(key)
        v._drag = dict(what="move", key=key, start=(0, 0), delta=(0, 0), moving=False, handle=None)
    before = np.array(v._box(key))
    others = {k: v._box(k) for k in [("ylabel", v.graph.layers[-1].id)] if k != key and kind != "layer"}
    d = np.array([-25, 18])
    if kind == "layer":
        v.move(key, *d)
    else:
        a = mid(before)
        drag(v, a, a + d)
    assert np.allclose(np.array(v._box(key)), before + np.tile(d, 2), atol=1.5)
    for k, b in others.items():
        assert np.allclose(v._box(k), b, atol=1.5)
    win.doc.undo()
    assert np.allclose(v._box(key), before, atol=1.5)


def test_text_tool(win, app):
    v = win.plot("line")
    v.set_tool("text")
    at = mid(v.axes[0].bbox.extents)
    mouse(v, "pressed", *at)
    v.editor.setPlainText("Peak $x^2$")
    v.editor.finish()
    o = v.graph.objects[0]
    assert v.tool == "select" and v.sel == ("object", o.id) and win.inspector.shape is o
    b = v._box(v.sel)
    assert abs(b[0] - at[0]) < 2
    drag(v, mid(b), mid(b) + [40, -30])
    assert np.allclose(v._box(v.sel), np.array(b) + [40, -30, 40, -30], atol=1.5)
    # every attachment keeps it in place; axis values follow the axis
    here = v._box(v.sel)
    for how in ("page", "data", "layer", "data"):
        v.attach(o.id, how)
        assert np.allclose(v._box(v.sel), here, atol=1.5)
    v.graph.layers[0].x.min, v.graph.layers[0].x.max = 100, 200
    win.doc.commit("x")
    assert v._box(v.sel) is None
    win.doc.undo()
    v.edit(v.sel)
    v.editor.setPlainText("")
    v.editor.finish()
    assert not v.graph.objects
    v.set_tool("text")
    mouse(v, "pressed", *at)
    v.editor.finish(False)
    app.sendPostedEvents(None, 52)
    assert not v.graph.objects


@pytest.mark.parametrize("tool", ["arrow", "segment", "rect", "ellipse"])
def test_draw_resize_delete(win, tool, tmp_path):
    v = win.plot("line")
    c = mid(v.axes[0].bbox.extents)
    v.set_tool(tool)
    drag(v, c, c + [80, 50])
    assert len(v.graph.objects) == 1 and v.tool == "select"
    h = v.handles()
    name = "p2" if "p2" in h else "ne"
    drag(v, h[name], np.array(h[name]) + [30, 20])
    assert np.allclose(v.handles()[name], np.array(h[name]) + [30, 20], atol=2)
    v.duplicate(v.sel[1])
    assert len(v.graph.objects) == 2
    f = str(tmp_path / "a.ordx")
    win._save(f)
    win.load(f)
    v = win.windows[win.doc.project.graphs[0].id]
    assert len(v.graph.objects) == 2
    v.select(("object", v.graph.objects[0].id))
    v.delete(v.sel)
    assert len(v.graph.objects) == 1 and v.sel is None
    v.export(str(tmp_path / "a.pdf"))


def test_resize_text_legend_and_layer(win):
    v = win.plot("line")
    for key in (("legend", v.graph.layers[0].id), ("layer", v.graph.layers[0].id)):
        v.select(key)
        b = v._box(key)
        h = v.handles()["se"]
        drag(v, h, np.array(h) + ([40, -25] if key[0] == "legend" else [-60, 60]))
        n = v._box(key)
        assert (n[2] - n[0] > b[2] - b[0]) == (key[0] == "legend")
    v.automatic_layout()
    assert v.graph.layers[0].rect is None


def test_layers_and_menus(win):
    v = win.plot("line")
    g = v.graph
    g.add_right_y()
    g.add_inset()
    win.doc.commit("layers")
    assert len(v.axes) == 3
    v.graph.layers[2].plots.append(v.graph.layers[0].plots.pop())
    win.doc.commit("move")
    keys = [None] + [(k, la.id) for la in v.graph.layers for k in ("legend", "title", "xlabel", "ylabel", "x", "y", "layer")]
    keys += [("plot", p.id) for la in v.graph.layers for p in la.plots]
    for k in keys:
        assert v.menu(k).actions()
        v.select(k)
        v.canvas.repaint()
    v.delete(("layer", v.graph.layers[0].id))
    assert len(v.axes) == 3
    v.delete(("layer", v.graph.layers[1].id))
    v.delete(("layer", v.graph.layers[1].id))
    assert len(v.axes) == 1 and v.graph.layout == "single"


def test_edit_labels_in_place_and_hide(win):
    v = win.plot("line")
    i = v.graph.layers[0].id
    v.edit(("xlabel", i))
    v.editor.setPlainText("Time (s)")
    v.editor.finish()
    assert v.axes[0].get_xlabel() == "Time (s)"
    v.delete(("xlabel", i))
    assert v.axes[0].get_xlabel() == ""
    leg, _ = v.figure.parts["legends"][i]
    b = leg.get_texts()[1].get_window_extent().extents
    mouse(v, "pressed", *mid(b), dbl=True)
    v.editor.setPlainText("Second")
    v.editor.finish()
    assert v.graph.layers[0].plots[1].label == "Second"


def test_layer_contents(win):
    from ordinate.ui.dialogs import LayerContents
    v = win.plot("line")
    d = LayerContents(v, win.doc.project, v.graph)
    d.right.item(0).setSelected(True)
    d.remove()
    d.left.item(0).setSelected(True)
    d.add()
    d.shift(-1)
    assert len(v.graph.layers[0].plots) == 2
    d.apply(v.graph)
    assert [win.doc.project.sheet(p.sheet_id).column(p.y_id).name for p in v.graph.layers[0].plots] == ["B", "C"]


def test_axis_options_and_object_list(win, app):
    v = win.plot("line")
    x = v.graph.layers[0].x
    x.reverse, x.step = True, 2.5
    win.doc.commit("axis")
    assert v.axes[0].xaxis.get_inverted() and 2.5 in v.axes[0].get_xticks()
    it = win.inspector.objects.topLevelItem(0).child(0)
    it.setCheckState(0, Qt.CheckState.Unchecked)
    for _ in range(3):
        app.processEvents()
    assert not v.graph.layers[0].plots[0].visible


def test_page_matches_export_shape(win, app):
    v = win.plot("line")
    app.processEvents()
    assert v.canvas.width() / v.canvas.height() == pytest.approx(6.4 / 4.8, rel=.01)
    win.inspector._set(lambda: v.graph, "width", 10.0)
    assert v.canvas.width() / v.canvas.height() == pytest.approx(10 / 4.8, rel=.01)
    assert v.figure.get_size_inches() == pytest.approx([10, 4.8], rel=.01)


def test_mask_points(win, app, monkeypatch, tmp_path):
    v = win.plot("scatter")
    app.processEvents()
    c = lambda: win.doc.project.books[0].sheets[0].columns[1]
    pid = v.graph.layers[0].plots[0].id
    c().set_cells({50: "500"})
    win.doc.commit("outlier")
    ax, x, y = v.figure.parts["points"][pid]
    px = ax.transData.transform((x[50], y[50]))
    v.set_tool("mask")
    drag(v, px - [15, 15], px + [8, 8])
    assert c().masked == [50] and v.tool == "mask"
    assert np.isnan(win._xy(None, c())[1][50])
    v.graph.show_masked = False
    win.doc.commit("hide")
    assert v.axes[0].get_ylim()[1] < 20
    m = win.windows[win.doc.project.books[0].id].table.model()
    assert "Masked" in m.data(m.index(54, 1), Qt.ItemDataRole.ToolTipRole)
    f = str(tmp_path / "m.ordx")
    win._save(f)
    win.load(f)
    assert c().masked == [50]
    c().set_mask([3], True)
    win.doc.project.books[0].sheets[0].sort_by(c(), True)
    win.doc.commit("sort")
    assert 0 in c().masked and len(c().masked) == 2
    v = win.windows[win.doc.project.graphs[0].id]
    v.unmask_all()
    assert not c().masked
    win.doc.undo()
    assert len(c().masked) == 2


def test_mask_click_toggles_and_leaves_fit_lines_alone(win, app):
    from ordinate.core.model import Plot
    v = win.plot("scatter")
    app.processEvents()
    g = v.graph
    s = win.doc.project.books[0].sheets[0]
    g.layers[0].plots.append(Plot("line", s.id, s.columns[0].id, s.columns[2].id))
    g.layers[0].plots.pop(1)
    win.doc.commit("x")
    v.set_tool("mask")
    b = v.axes[0].bbox.extents
    drag(v, np.array(b[:2]) + 1, np.array(b[2:]) - 1)
    cols = win.doc.project.books[0].sheets[0].columns
    assert len(cols[1].masked) == 101 and not cols[2].masked
    win.doc.undo()
    ax, x, y = v.figure.parts["points"][v.graph.layers[0].plots[0].id]
    px = ax.transData.transform((x[20], y[20]))
    for want in ([20], []):
        mouse(v, "pressed", *px)
        mouse(v, "released", *px)
        assert win.doc.project.books[0].sheets[0].columns[1].masked == want


def test_mask_from_sheet_and_every_plot_type(win):
    t = win.view.table
    from PySide6.QtCore import QItemSelection
    m = t.model()
    t.selectionModel().select(QItemSelection(m.index(4, 1), m.index(8, 1)), t.selectionModel().SelectionFlag.ClearAndSelect)
    win.view.mask(True)
    assert win.view.sheet.columns[1].masked == [0, 1, 2, 3, 4]
    book = win.view
    for p in mw.PLOTS:
        if p and p[1] != "contour":
            win.space.activate(book)
            book.table.clearSelection()
            assert win.plot(p[1], p[2]).axes
    win.space.activate(book)
    win.view.sheet.columns[1].masked = list(range(101))
    win.doc.commit("all")
    assert all(w.axes for w in win.windows.values() if hasattr(w, "axes"))


@pytest.mark.parametrize("reverse", [False, True])
def test_region(win, app, reverse):
    v = win.plot("scatter")
    v.graph.layers[0].x.reverse = reverse
    win.doc.commit("x")
    app.processEvents()
    ax = v.axes[0]
    X = lambda u: ax.transData.transform((u, 3))
    v.set_tool("region")
    drag(v, X(3), X(7))
    r = v.region
    assert v.tool == "select" and r.active and r.range == pytest.approx((3, 7), abs=.05)
    area = float(r.text.text().split("Area = ")[1].split(",")[0])
    assert area == pytest.approx(8 * np.sqrt(np.pi), rel=.06)
    b = r.box()
    drag(v, (b[2], (b[1] + b[3]) / 2), (b[2] + (X(8) - X(7))[0] * (-1 if reverse else 1), 200))
    assert r.range == pytest.approx((2, 7) if reverse else (3, 8), abs=.1)
    b = r.box()
    at = np.array([(b[0] + b[2]) / 2, b[3] - 5])
    before = r.range
    drag(v, at, at + [-30, 0])
    assert r.range[1] - r.range[0] == pytest.approx(before[1] - before[0]) and r.range != before
    r.range = (3, 7)
    for mode in ("Statistics", "Find peaks", "Integrate", "Quick fit"):
        r.mode.setCurrentText(mode)
        assert r.output, r.text.text()
        v.canvas.repaint()
        r._keep()
    names = [s.name for s in win.doc.project.books[0].sheets]
    assert {"Integrals", "Region statistics", "Region peaks"} <= set(names)
    par = next(s for s in win.doc.project.books[0].sheets if s.name.startswith("Fit parameters"))
    assert par.columns[1].values[1] == pytest.approx(5, abs=.03)
    r.mode.setCurrentText("Integrate")
    r._keep()
    s = next(s for s in win.doc.project.books[0].sheets if s.name == "Integrals")
    assert s.nrows == 2
    for name in [r.option.itemText(i) for i in range(r.option.count())]:
        r.option.setCurrentText(name)
    r.mode.setCurrentText("Quick fit")
    for i in range(r.option.count()):
        r.option.setCurrentIndex(i)
        v.canvas.repaint()
    r.range = (100, 200)
    r.calculate()
    assert not r.keep.isEnabled()
    r.close_region()
    assert not r.active


def test_reader(win, app):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QKeyEvent
    v = win.plot("scatter")
    app.processEvents()
    pid = v.graph.layers[0].plots[0].id
    ax, x, y = v.figure.parts["points"][pid]
    v.set_tool("reader")
    mouse(v, "pressed", *ax.transData.transform((x[40], y[40])))
    assert v.reader.at == (pid, 40)
    key = lambda k: v.key_pressed(QKeyEvent(QEvent.Type.KeyPress, k, Qt.KeyboardModifier.NoModifier))
    key(Qt.Key.Key_Right)
    assert v.reader.at == (pid, 41)
    v.canvas.repaint()
    key(Qt.Key.Key_M)
    assert win.doc.project.books[0].sheets[0].columns[1].masked == [41]
    key(Qt.Key.Key_Return)
    assert v.graph.objects[0].attach == "data"
    key(Qt.Key.Key_Up)
    assert v.reader.at[0] != pid
    key(Qt.Key.Key_Escape)
    assert v.reader.at is None and v.tool == "select"


def test_templates(win, monkeypatch, tmp_path):
    from ordinate.core import templates
    d = str(tmp_path / "t")
    monkeypatch.setattr(mw.MainWindow, "template_dir", property(lambda self: d))
    monkeypatch.setattr(mw.QInputDialog, "getText", lambda *a, **k: ("My look/1", True))
    book = win.view
    v = win.plot("scatter", "double_y")
    g = v.graph
    g.width, g.font_size = 9.0, 14.0
    g.layers[0].plots[0].color, g.layers[0].plots[0].marker = "#123456", "s"
    g.layers[0].legend_pos = [.2, .3]
    g.layers[0].x.label = "mine"
    win.save_template()
    assert templates.names(d) == ["My look_1"]
    win.space.activate(book)
    w = win.plot_template("My look_1")
    h = w.graph
    assert (h.layout, h.width, h.layers[0].plots[0].color, h.layers[0].plots[0].kind, h.layers[0].x.label) == ("double_y", 9, "#123456", "scatter", "")
    for name in templates.BUILTIN:
        win.apply_template(name)
        assert w.axes
    assert h.layers[0].plots[0].color == "#123456"
    win.copy_format()
    win.space.activate(book)
    z = win.plot("line")
    win.paste_format()
    assert z.axes and z.graph.width == 6.4
    (tmp_path / "t" / "bad.json").write_text('{"format":"ordinate-template","page":{"width":"x","font_size":null},"layers":[{"legend_pos":["a"],"plots":[{"color":5}]}]}')
    win._template_menus()
    win.apply_template("bad")
    assert z.axes and z.graph.width == 6.4
    (tmp_path / "t" / "worse.json").write_text("[1]")
    with pytest.raises(ValueError):
        win.apply_template("worse")


def gauss_fit(win, monkeypatch):
    def fake(d):
        if d.result is None:
            d.kind.setCurrentText("Gaussian")
            d.run()
        return 1
    monkeypatch.setattr(FitDialog, "exec", fake)
    v = win.plot("scatter")
    win.fit()
    return v


def sheet(win, start, book=0):
    return next(s for s in win.doc.project.books[book].sheets if s.name.startswith(start))


def test_live_fit(win, monkeypatch, tmp_path):
    v = gauss_fit(win, monkeypatch)
    src = lambda: win.doc.project.books[0].sheets[0].columns[1]
    xc = lambda: sheet(win, "Fit parameters").columns[1].values[1]
    assert xc() == pytest.approx(5, abs=.03)
    stamp = win.doc.project.operations[0].stamp
    win.inspector._set(lambda: v.graph, "font_size", 13.0)
    assert win.doc.project.operations[0].stamp == stamp
    src().values = np.roll(src().values, 20)
    win.doc.commit("edit")
    assert xc() == pytest.approx(7, abs=.05)
    assert np.argmax(sheet(win, "Fit curve").columns[1].values) == pytest.approx(700, abs=8)
    assert "7.0" in win.doc.project.notes[0].text or "6.9" in win.doc.project.notes[0].text
    win.doc.undo()
    assert xc() == pytest.approx(5, abs=.03)
    win.doc.redo()
    f = str(tmp_path / "l.ordx")
    win._save(f)
    win.load(f)
    src().values = np.roll(src().values, -20)
    win.doc.commit("edit")
    assert xc() == pytest.approx(5, abs=.03)
    # masking counts as a change; a failed fit keeps the old result and says so
    before = xc()
    src().set_mask([49, 50, 51], True)
    win.doc.commit("mask")
    assert xc() != before
    good = xc()
    src().set_mask(range(101), True)
    win.doc.commit("mask")
    assert xc() == good and "Not updated" in sheet(win, "Fit parameters").columns[1].error
    src().masked = []
    win.doc.commit("unmask")
    assert xc() == pytest.approx(before, rel=1e-8) and not sheet(win, "Fit parameters").columns[1].error


def test_live_change_parameters_lock_and_unlink(win, monkeypatch):
    v = gauss_fit(win, monkeypatch)
    win.inspector.select_plot(v.graph.layers[0].plots[-1].id)
    op = win.current_op()

    def change(d):
        assert d.kind.currentText() == "Gaussian" and d.result is not None
        d.kind.setCurrentText("Lorentzian")
        d.run()
        return 1
    monkeypatch.setattr(FitDialog, "exec", change)
    win.change_op()
    op = win.doc.project.operation(op.id)
    assert op.params["kind"] == "Lorentzian" and sheet(win, "Fit parameters").columns[1].comments == "Lorentzian"
    par = sheet(win, "Fit parameters")
    book = win.show_item(win.doc.project.books[0].id)
    book.show_sheet(par.id)
    m = book.table.model()
    assert m.data(m.index(3, 1)).startswith("Live") and not m.flags(m.index(4, 1)) & Qt.ItemFlag.ItemIsEditable
    old = par.columns[1].values[0]
    m.set_block({(4, 1): "1", (3, 1): "i"}, "x")
    assert sheet(win, "Fit parameters").columns[1].values[0] == old and not sheet(win, "Fit parameters").columns[1].formula
    win.toggle_auto()
    src = win.doc.project.books[0].sheets[0].columns[1]
    src.values = src.values * 2
    win.doc.commit("x")
    assert sheet(win, "Fit parameters").columns[1].values[0] == old and "Out of date" in sheet(win, "Fit parameters").columns[1].error
    win.recalculate()
    assert sheet(win, "Fit parameters").columns[1].values[0] != old
    win.unlink_op()
    assert not win.doc.project.operations
    m.set_block({(4, 1): "1"}, "x")
    assert sheet(win, "Fit parameters").columns[1].values[0] == 1


@pytest.mark.parametrize("op", analysis.OPS, ids=lambda o: o.name)
def test_live_analysis_matches_a_fresh_run(win, monkeypatch, op):
    monkeypatch.setattr(mw, "ask_params", lambda _, o: {q.name: q.default for q in o.params})
    win.run_op(op)
    src = win.doc.project.books[0].sheets[0]
    src.columns[1].values = src.columns[1].values * 3 + 1
    win.doc.commit("x")
    want = op.run(src.columns[0].values, src.columns[1].values, **{q.name: q.default for q in op.params})
    got = win.doc.project.books[0].sheets[1].columns
    for (_, _, v), c in zip(want, got):
        np.testing.assert_allclose(c.values, v)


def test_live_chain_and_measurement(win, monkeypatch, app):
    monkeypatch.setattr(mw, "ask_params", lambda _, o: {q.name: q.default for q in o.params})
    by = {o.name: o for o in analysis.OPS}
    win.run_op(by["Smooth"])
    v = win.view
    win.inspector.select_plot(v.graph.layers[0].plots[-1].id)
    win.run_op(by["Differentiate"])
    v = win.plot("scatter") if hasattr(win.view, "table") else win.show_item(v.item_id)
    v.region.start(v.graph.layers[0].id, 3, 7)
    v.region._keep()
    area = lambda: next(c for c in sheet(win, "Integrals").columns if c.long_name == "Area").values[0]
    a, d = area(), sheet(win, "Differentiate").columns[1].values.copy()
    src = win.doc.project.books[0].sheets[0].columns[1]
    src.values = src.values * 2
    win.doc.commit("x")
    assert area() == pytest.approx(2 * a)
    np.testing.assert_allclose(sheet(win, "Differentiate").columns[1].values, 2 * d)
    win.doc.project.books[0].sheets[0].columns.pop(1)
    win.doc.commit("delete source")
    assert "deleted" in win.doc.project.operations[0].error
    win.doc.undo()
    assert not win.doc.project.operations[0].error
    win.doc.project.remove(win.doc.project.books[0].id)
    win.doc.commit("delete book")
    assert not win.doc.project.operations


def test_batch(win, monkeypatch, tmp_path, app):
    from ordinate.core import batch
    v = gauss_fit(win, monkeypatch)
    v.region.start(v.graph.layers[0].id, 2, 8)
    v.region._keep()
    win.doc.project.books[0].sheets[0].columns[1].masked = [0, 1]
    win.doc.commit("m")
    x = np.linspace(0, 10, 101)
    files = []
    for c in (3, 4, 6, 7):
        f = tmp_path / f"run{c}.csv"
        np.savetxt(f, np.column_stack([x, 1 + 5 * np.exp(-((x - c) ** 2)), x]), delimiter=",", header="x,y,z", comments="")
        files.append(str(f))
    bad = tmp_path / "bad.csv"
    bad.write_text("a\n1\n2\n")
    flat = tmp_path / "flat.csv"
    flat.write_text("x,y,z\n" + "1,,1\n2,,2\n3,,3\n")
    files += [str(bad), str(flat), str(tmp_path / "missing.csv")]
    before = len(win.doc.project.books)
    out = tmp_path / "out"
    out.mkdir()
    (out / "run3 - Graph1.png").write_text("mine")
    win.run_batch(win.doc.project.books[0].id, files, keep=True, with_graphs=True, export_to=str(out), ext="png")
    res = win.doc.project.books[-1]
    s = res.sheets[0]
    col = lambda end: next(c for c in s.columns if c.long_name.startswith(end))
    assert list(s.columns[0].values) == ["run3", "run4", "run6", "run7", "bad", "flat", "missing"]
    assert col("xc ·").values[:4] == pytest.approx([3, 4, 6, 7], abs=1e-5) and np.isnan(col("xc ·").values[4:]).all()
    assert col("H ·").values[:4] == pytest.approx([5] * 4, abs=1e-5)
    problem = col("Problem").values
    assert not any(problem[:4]) and all(problem[4:])
    assert (out / "run3 - Graph1.png").read_text() == "mine" and (out / "run3 - Graph1 2.png").exists()
    # each kept copy is live and separate from the template
    copy = next(b for b in win.doc.project.books if b.name == "run4")
    assert copy.sheets[0].columns[1].masked == []
    c = copy.sheets[0].columns[1]
    c.values = np.roll(c.values, 10)
    win.doc.commit("edit")
    par = next(q for q in next(b for b in win.doc.project.books if b.name == "run4").sheets if q.name.startswith("Fit parameters"))
    assert par.columns[1].values[1] == pytest.approx(5, abs=.02)
    assert sheet(win, "Fit parameters").columns[1].values[1] == pytest.approx(5, abs=.03)
    g = next(g for g in win.doc.project.graphs if g.name.startswith("run7"))
    assert win.show_item(g.id).axes
    win.doc.undo()
    win.doc.undo()
    assert len(win.doc.project.books) == before
    win.run_batch(win.doc.project.books[0].id, files[:2], keep=False, with_graphs=False)
    assert len(win.doc.project.books) == before + 1


def test_batch_dialog(win, monkeypatch, tmp_path):
    from ordinate.ui.dialogs import BatchDialog
    with pytest.raises(ValueError):
        win.batch()
    gauss_fit(win, monkeypatch)
    for n in ("b10.csv", "b2.csv", ".hidden.csv", "x.jpg"):
        (tmp_path / n).write_text("1,2\n")
    d = BatchDialog(win, win.doc.project, win.doc.project.books[0])
    assert not d.ok.isEnabled()
    monkeypatch.setattr("ordinate.ui.dialogs.QFileDialog.getExistingDirectory", lambda *a: str(tmp_path))
    d._folder()
    d._folder()
    assert [os.path.basename(p) for p in d.options()["paths"]] == ["b2.csv", "b10.csv"]


# -- Peak Analyzer and crash recovery --------------------------------------------------
def _peak_dialog(win, **kw):
    from ordinate.ui.peak_dialog import PeakDialog
    c = win.doc.project.books[0].sheets[0].columns
    d = PeakDialog(win, c[0].numbers(), c[1].numbers(), None, "B", "A", **kw)
    d.show()
    d.canvas.draw()
    return d


def _mpl(d, name, x, y, button=1, dbl=False):
    from matplotlib.backend_bases import MouseEvent
    px, py = d.ax.transData.transform((x, y))
    d.canvas.callbacks.process(name, MouseEvent(name, d.canvas, px, py, button, dblclick=dbl))
    d.canvas.draw()


def test_peak_dialog(win, app):
    d = _peak_dialog(win)
    d.method.setCurrentIndex(d.method.findData("anchors"))
    d.canvas.draw()
    n = len(d.p["base"]["anchors"])
    _mpl(d, "button_press_event", 2, 6, dbl=True)
    assert len(d.p["base"]["anchors"]) == n + 1
    _mpl(d, "button_press_event", 2, 6)
    _mpl(d, "motion_notify_event", 2.5, 2)
    _mpl(d, "button_release_event", 2.5, 2)
    assert d.p["base"]["anchors"][-1] == pytest.approx([2.5, 2])
    _mpl(d, "button_press_event", 2.5, 2, button=3)
    assert len(d.p["base"]["anchors"]) == n
    d.next.click()
    d.canvas.draw()
    assert [round(q["xc"]) for q in d.p["peaks"]] == [5]
    _mpl(d, "button_press_event", 8, 1, dbl=True)
    assert len(d.p["peaks"]) == 2
    _mpl(d, "button_press_event", 8, 1)
    _mpl(d, "motion_notify_event", 9, 1)
    _mpl(d, "button_release_event", 9, 1)
    assert d.p["peaks"][1]["xc"] == pytest.approx(9)
    _mpl(d, "button_press_event", 9, 1, button=3)
    d.next.click()
    assert d.result.rows[0]["Center"] == pytest.approx(5, abs=.05) and d.next.isEnabled()
    it = d.table.item(0, 0)
    it.setText("5.2")
    d.table.item(0, 0).setCheckState(Qt.CheckState.Checked)
    d.table.item(0, 0).setText("5.2")
    assert d.result.rows[0]["Center"] == 5.2
    for k in range(d.shape.count()):
        d.shape.setCurrentIndex(k)
        assert d.result, d.problem
    d.shape.setCurrentIndex(0)
    d.robust.setCurrentIndex(2)
    assert d.result
    d.tabs[0].click()
    d.lo.setText("abc")
    d._base_changed()
    assert not d.next.isEnabled()
    d.close()


def test_peaks_in_project(win, monkeypatch):
    from ordinate.ui.peak_dialog import PeakDialog
    state = {}

    def accept(d):
        d.go(1)
        if state.get("more"):
            x, y = d.data
            d.p["peaks"] = [*d.p["peaks"], {"xc": 8.0, "w": 1.0, "H": 0.1}]
        d.go(2)
        return 1
    monkeypatch.setattr(PeakDialog, "exec", accept)
    win.peaks()
    g = win.view.graph
    assert len(g.layers[0].plots) == 4 and win.view.axes
    op = win.doc.project.operations[0]
    s = win.doc.project.books[0].sheets[0]
    s.columns[1].values = s.columns[1].values * 2
    win.doc.commit("x")
    assert win.doc.project.operations[0].rows[0]["Height"] == pytest.approx(16, abs=.5)
    state["more"] = True
    monkeypatch.setattr(win, "current_op", lambda *_: win.doc.project.operations[0])
    win.change_op()
    assert len(win.doc.project.operations[0].rows) == 2 and len(win.view.graph.layers[0].plots) == 5
    win.doc.undo()
    assert len(win.view.graph.layers[0].plots) == 4


def test_recovery(win, app, tmp_path, monkeypatch):
    import glob
    from ordinate.ui.recovery import Recovery
    a = Recovery(win, str(tmp_path))
    a.tick()
    a.wait()
    copies = lambda: glob.glob(str(tmp_path / "*.ordx"))
    assert len(copies()) == 1
    other = Recovery(win, str(tmp_path))
    assert other.orphans() == []  # its program is still running
    a.timer.stop()
    a.lock.unlock()               # as after a crash
    assert len(other.orphans()) == 1
    a.last = a.thread = None
    win.doc._saved = win.doc._state
    win.doc.changed.emit()
    win.doc.reset(type(win.doc.project)())
    monkeypatch.setattr(other, "ask", lambda *_: "later")
    other.offer()
    assert len(copies()) == 1 and not win.doc.dirty
    monkeypatch.setattr(other, "ask", lambda *_: "recover")
    other.offer()
    assert win.doc.dirty and len(win.doc.project.books[0].sheets[0].columns) == 3
    assert copies() == [other.base + ".ordx"]
    win.doc.save(str(tmp_path.parent / "saved.ordx"))
    assert copies() == []
    other.finish()


# -- panels, new graph types, worksheet tools ------------------------------------------
@pytest.mark.parametrize("p", [p for p in mw.MORE if p], ids=lambda p: p[0])
def test_more_plots(win, p):
    v = win.plot(p[1], p[2])
    assert v.axes
    v.canvas.draw()
    from types import SimpleNamespace
    for key in [("plot", v.graph.layers[0].plots[0].id), ("layer", v.graph.layers[0].id)]:
        v.select(key)
        v.menu(key, (200, 200))
        v.grab()
    for x in range(20, 500, 60):
        v.hit(SimpleNamespace(x=x, y=x * .7, xdata=0, ydata=0, inaxes=v.axes[0], canvas=v.canvas, guiEvent=None, button=None, name="m", key=None))
    win.doc.undo()


def test_combine_dialog(win, monkeypatch):
    from ordinate.ui.dialogs import CombineDialog
    a = win.plot("line").item_id
    win.show_item(win.doc.project.books[0].id)
    win.plot("scatter")
    monkeypatch.setattr(CombineDialog, "exec", lambda d: 1)
    win.combine()
    g = win.view.graph
    assert len(g.boxes()) == 2 and g.columns == 2 and g.letters and win.doc.project.item(a)
    win.arrange(1)
    assert win.view.graph.columns == 1
    v = win.view
    v.move(("layer", v.graph.layers[1].id), 20, 10)
    assert v.graph.layers[1].rect and len(v.axes) == 2
    win.arrange(0)
    assert v.graph.columns == 2 and not v.graph.layers[1].rect
    v.delete(("layer", v.graph.layers[0].id))
    assert v.graph.layout == "single"
    win.doc.undo()
    assert len(v.axes) == 2


def test_rotate_3d(win):
    v = win.plot("scatter3d")
    b = v.axes[0].bbox
    r = v.canvas.device_pixel_ratio
    from matplotlib.backend_bases import MouseEvent
    ev = lambda n, dx: v.canvas.callbacks.process(n, MouseEvent(n, v.canvas, b.x0 + b.width / 2 + dx * r, b.y0 + b.height / 2, 1))
    ev("button_press_event", 0)
    ev("motion_notify_event", 60)
    ev("button_release_event", 60)
    assert v.graph.layers[0].azim != -60 and v.axes[0].azim == pytest.approx(v.graph.layers[0].azim)
    win.doc.undo()
    assert v.axes[0].azim == -60


def test_reference_line(win):
    v = win.plot("line")
    v.add_reference("hline")
    o = v.graph.objects[0]
    y = o.y
    v.canvas.draw()
    v.move(("object", o.id), 30, 40)
    o = v.graph.objects[0]
    assert o.y > y and v.handles() == {}
    px = v.axes[0].transData.transform((2, o.y))
    from types import SimpleNamespace
    assert v.hit(SimpleNamespace(x=px[0], y=px[1])) == ("object", o.id)
    v.duplicate(o.id)
    v.menu(("object", o.id))
    v.add_reference("vline", tuple(px))
    win.inspector.show_key(("object", v.graph.objects[-1].id))
    v.graph.objects[-1].text = "here"
    win.doc.commit("x")
    v.delete(("object", o.id))
    assert len(v.graph.objects) == 2
    ax = v.graph.layers[0].x
    ax.break_from, ax.break_to = 3, 7
    win.doc.commit("break")
    assert v.axes


def test_drag_columns(win, app):
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QDropEvent
    book = win.view
    gv = win.plot("scatter")
    win.show_item(book.item_id)
    book.table.selectColumn(2)
    n = len(gv.graph.layers[0].plots)
    c = gv.canvas
    b = gv.axes[0].bbox
    r = c.device_pixel_ratio
    pos = QPointF(c.x() + (b.x0 + b.x1) / 2 / r, c.y() + c.height() - (b.y0 + b.y1) / 2 / r)
    mime = book.table.column_mime()
    gv.aim(gv.page._at(type("E", (), {"position": lambda s: pos})()))
    assert gv._aim == gv.graph.layers[0].id
    ev = QDropEvent(pos, Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    gv.page.dropEvent(ev)
    app.processEvents()
    ps = gv.graph.layers[0].plots
    assert len(ps) == n + 1 and ps[-1].kind == "scatter"
    book.table.selectColumn(0)
    gv.drop_columns(*__import__("json").loads(bytes(book.table.column_mime().data("application/x-ordinate-columns"))).values(), (0, 0))
    assert len(gv.graph.layers[0].plots) == n + 1


def test_press_on_selected_column(win, app, monkeypatch):
    from PySide6.QtTest import QTest
    from PySide6.QtCore import QPoint
    t = win.view.table
    started = []
    monkeypatch.setattr(t, "_drag_columns", lambda: started.append(1))
    t.selectColumn(1)
    t.selectionModel().select(t.model().index(0, 2), t.selectionModel().SelectionFlag.Select | t.selectionModel().SelectionFlag.Columns)
    h = t.horizontalHeader()
    at = QPoint(h.sectionViewportPosition(1) + 50, 10)
    vp, L = h.viewport(), Qt.MouseButton.LeftButton
    QTest.mousePress(vp, L, Qt.KeyboardModifier.NoModifier, at)
    QTest.mouseMove(vp, at + QPoint(40, 60))
    app.processEvents()
    QTest.mouseRelease(vp, L, Qt.KeyboardModifier.NoModifier, at + QPoint(40, 60))
    assert started and len(t.selectionModel().selectedColumns()) == 2
    QTest.mouseClick(vp, L, Qt.KeyboardModifier.NoModifier, at)
    assert [i.column() for i in t.selectionModel().selectedColumns()] == [1]


def test_filter_view(win, monkeypatch):
    from ordinate.ui.dialogs import FilterDialog
    v = win.view
    cid = v.sheet.columns[0].id
    monkeypatch.setattr(FilterDialog, "exec", lambda d: 1)
    monkeypatch.setattr(FilterDialog, "filters", lambda d: [{"col": cid, "op": "ge", "a": "9", "b": ""}])
    win.filter_rows()
    m = v.table.model()
    assert m.shown() == 11 and m.headerData(4, Qt.Orientation.Vertical) == "91" and v.filterbar.isVisibleTo(v)
    m.setData(m.index(4, 1), "77")
    assert v.sheet.columns[1].values[90] == 77
    v.table.selectColumn(1)
    v.mask(True)
    assert v.sheet.columns[1].masked == list(range(90, 101))
    v.table.copy()
    assert len(QGuiApplication.clipboard().text().split("\n")) == 11
    v.clear_filter()
    assert m.shown() == 101 and not v.filterbar.isVisibleTo(v)
    win.doc.undo()
    assert m.shown() == 11


def test_filter_dialog(win):
    from ordinate.ui.dialogs import FilterDialog, MergeDialog
    s = win.view.sheet
    d = FilterDialog(win, s)
    d.add({"col": s.columns[1].id, "op": "between", "a": "1", "b": "2"})
    assert d.filters()[1] == {"col": s.columns[1].id, "op": "between", "a": "1", "b": "2"} and len(d.filters()) == 2


def test_sheet_tools(win, monkeypatch):
    from ordinate.ui.dialogs import MergeDialog
    v = win.view
    names = [c.name for c in v.sheet.columns]
    v.table.selectColumn(2)
    v.move_columns(-1)
    assert [c.name for c in v.sheet.columns] == [names[0], names[2], names[1]]
    win.transpose()
    assert len(v.book.sheets) == 2 and v.sheet is v.book.sheets[1]
    v.show_sheet(v.book.sheets[0].id)
    win.stack()
    assert len(v.sheet.columns) == 3
    v.show_sheet(v.book.sheets[0].id)
    monkeypatch.setattr(MergeDialog, "exec", lambda d: 1)
    win.merge()
    assert len(v.book.sheets) == 4


def test_find_replace_dialog(win):
    s = win.doc.project.books[0].sheets[0]
    s.columns[2].set_cells({0: "-99.5", 5: "-99.5"})
    f = s.add(np.zeros(0))
    f.formula = "C"
    win.doc.commit("x")
    win.find()
    d = win._find
    d.what.setText("-99.5")
    d.whole.setChecked(True)
    d.find_next()
    assert (d.at, d.note.text()) == ((s.columns[2].id, 0), "1 of 4")
    d.new.setText("7")
    d.replace()
    s = win.doc.project.books[0].sheets[0]
    assert s.columns[2].values[0] == 7 and d.at[1] == 5
    d.replace_all()
    s = win.doc.project.books[0].sheets[0]
    assert s.columns[2].values[5] == 7
    win.doc.undo()
    assert win.doc.project.books[0].sheets[0].columns[2].values[5] == -99.5
    exact = win.doc.project.books[0].sheets[0].columns[1].values.copy()   # replacing part of a number keeps its digits
    d.whole.setChecked(False)
    d.what.setText("zzz")
    d.replace_all()
    assert np.array_equal(exact, win.doc.project.books[0].sheets[0].columns[1].values)


def test_gallery(win, monkeypatch):
    from ordinate.ui.gallery import ALL, Gallery, suggest, thumb
    assert all(not thumb(*k).isNull() for k in ALL)
    v = win._book_view()
    s = v.sheet
    assert ("line", "double_y") in suggest(s, [])
    d = Gallery(win, ("Book1", s, []), ["Mine"], True)
    assert d.buttons["Several plots", "line", "side"].isEnabled()
    one = Gallery(win, ("Book1", s, [s.columns[1]]), [], False).buttons["Several plots", "line", "side"]
    assert not one.isEnabled() and "two Y" in one.toolTip()
    d.buttons["Several plots", "line", "side"].click()
    assert d.choice == ("plot", "line", "side")
    assert not Gallery(win, None, [], False).buttons["Lines and points", "line", "single"].isEnabled()

    def choose(self):
        self.choice = ("plot", "scatter", "single")
        return True
    monkeypatch.setattr(Gallery, "exec", choose)
    for n in (1, 2):       # the second time a graph is in front, so the workbook used last is plotted
        win.new_graph()
        assert len(win.doc.project.graphs) == n and isinstance(win.view, mw.GraphView)
        assert len(win.doc.project.graphs[-1].layers[0].plots) == 2


def test_every_gallery_type_draws(win):
    from ordinate.ui.gallery import ALL
    win._book_view().sheet.add(np.sin(np.linspace(0, 9, 101)), "Z")
    win.doc.commit("z")
    for kind, layout in ALL:
        win.show_item(win.doc.project.books[0].id)
        if kind == "surface":
            continue
        assert isinstance(win.plot(kind, layout), mw.GraphView), kind


def test_compare_from_fit(win, monkeypatch):
    from ordinate.ui.compare_dialog import CompareDialog
    monkeypatch.setattr(CompareDialog, "exec", lambda self: (self.use(), True)[1])
    monkeypatch.setattr(FitDialog, "exec", lambda self: self.result is not None)
    win.fit(True)
    op = win.doc.project.operations[0]
    assert op.kind == "fit" and op.params["kind"] == "Gaussian"


@pytest.mark.parametrize("from_graph", [False, True])
def test_global_fit_dialog(win, monkeypatch, from_graph):
    from ordinate.ui.global_dialog import GlobalDialog
    s = win._book_view().sheet
    x = s.columns[0].values
    s.columns[1].values, s.columns[2].values = 1 + 2 * np.exp(-x / 3), 1 + 5 * np.exp(-x / 3)
    win.doc.commit("d")
    if from_graph:
        win.plot("scatter")

    def drive(self):
        if not self.result:
            self.kind.setCurrentText("Exponential decay")
            for i in (0, 2):
                self.table.item(i, 1).setCheckState(Qt.CheckState.Checked)
            assert not self.ok.isEnabled()
            self.run()
        assert self.result.parts[1].values == pytest.approx([1, 5, 3], rel=1e-4)
        return True
    monkeypatch.setattr(GlobalDialog, "exec", drive)
    win.global_fit()
    g = win.doc.project.graphs[0]
    assert len(win.doc.project.graphs) == 1 and len(g.layers[0].plots) == 4
    assert g.layers[0].plots[2].color == g.layers[0].plots[0].color
    win.show_item(win.doc.project.books[0].id).show_sheet(win.doc.project.operations[0].outputs[0][0])
    win.change_op()
    assert not win.doc.project.operations[0].error
    win.doc.undo()
    win.doc.undo()
    assert not win.doc.project.operations


def test_global_dialog_bad_input(win):
    from ordinate.ui.global_dialog import GlobalDialog
    s = win._book_view().sheet
    d = GlobalDialog(win, win.doc.project, [[s.id, s.columns[0].id, c.id, None, c.name] for c in s.columns[1:3]])
    d.table.item(0, 2).setText("abc")
    d.run()
    assert "not a number" in d.text.toPlainText() and d.result is None
    d.kind.setCurrentText(CUSTOM)
    d.expr.setText("a*(")
    d.expr.editingFinished.emit()
    d.run()
    assert d.result is None
    d.expr.setText("a*x+b")
    d.expr.editingFinished.emit()
    d.list.item(0).setCheckState(Qt.CheckState.Unchecked)
    d.run()
    assert "at least two" in d.text.toPlainText()


def test_statistics_by_group(win, monkeypatch):
    s = win._book_view().sheet
    s.columns[0].values, s.columns[1].values = np.repeat(["a", "b"], 10), np.arange(20.)
    win.doc.commit("d")
    out = []
    monkeypatch.setattr(win, "write_log", out.append)
    v = win._book_view()
    monkeypatch.setattr(v, "selected", lambda: v.sheet.columns[:2])
    win.run_stat("One-way ANOVA", analysis.anova)
    assert "a - b: -10" in out[0]
    from ordinate.ui.gallery import suggest
    assert suggest(v.sheet, v.selected())[0] == ("box", "single")
    gv = win.plot("meanbar")
    p = gv.graph.layers[0].plots[0]
    win.inspector.show_graph(gv.item_id)
    assert p.group_id and p.show_points
