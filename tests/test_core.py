import numpy as np
import pytest
from matplotlib.figure import Figure
from scipy import optimize, stats

from ordinate.core import analysis as an
from ordinate.core import fitting as ft
from ordinate.core import formula as fx
from ordinate.core.importers import export_csv, import_file, parse_text
from ordinate.core.model import Layer, Plot, Project, Sheet
from ordinate.core.render import KINDS, render

rng = np.random.default_rng(1)

# NIST StRD "Misra1a" reference problem and certified values
MX = np.array([77.6, 114.9, 141.1, 190.8, 239.9, 289, 332.8, 378.4, 434.8, 477.3, 536.8, 593.1, 689.1, 760])
MY = np.array([10.07, 14.73, 17.94, 23.93, 29.61, 35.18, 40.02, 44.82, 50.76, 55.05, 61.01, 66.40, 75.47, 81.78])


def test_nist_misra1a():
    for start in ([500, 1e-4], [250, 5e-4]):
        r = ft.fit(ft.MODELS["Exponential saturation"], MX, MY, start)
        assert r.values == pytest.approx([2.3894212918e2, 5.5015643181e-4], rel=1e-6)
        assert r.errors == pytest.approx([2.7070075241, 7.2668688436e-6], rel=1e-4)
        assert r.chi2 == pytest.approx(1.2455138894e-1, rel=1e-6)


def test_linear_matches_scipy_and_bands():
    x = np.linspace(0, 10, 30)
    y = 2 + 3 * x + rng.normal(0, 1, 30)
    m = ft.MODELS["Linear"]
    r, s = ft.fit(m, x, y, [0, 0]), stats.linregress(x, y)
    assert r.values == pytest.approx([s.intercept, s.slope])
    assert r.errors == pytest.approx([s.intercept_stderr, s.stderr])
    assert r.r2 == pytest.approx(s.rvalue**2)
    s2, sx = r.red_chi2, np.sum((x - x.mean()) ** 2)
    g = np.array([-3.0, 5, 12])
    lev = 1 / 30 + (g - x.mean()) ** 2 / sx
    c, p = r.bands(g)
    assert c == pytest.approx(r.tcrit * np.sqrt(s2 * lev))
    assert p == pytest.approx(r.tcrit * np.sqrt(s2 * (1 + lev)))


@pytest.mark.parametrize("absolute", [True, False])
def test_weighted_matches_curve_fit(absolute):
    x = np.linspace(0.1, 5, 40)
    sig = 0.02 + 0.02 * x
    m = ft.MODELS["Exponential decay"]
    y = m.func(x, 0.5, 2, 1.5) + rng.normal(0, sig)
    r = ft.fit(m, x, y, m.guess(x, y), sigma=sig, absolute_sigma=absolute)
    p, c = optimize.curve_fit(m.func, x, y, [0.5, 2, 1.5], sigma=sig, absolute_sigma=absolute)
    assert r.values == pytest.approx(p, rel=1e-4)
    assert r.errors == pytest.approx(np.sqrt(np.diag(c)), rel=1e-3)


TRUE = {"Linear": [1, 2], "Polynomial, order 2": [1, -2, .5], "Polynomial, order 3": [1, -2, .5, .1],
        "Polynomial, order 4": [1, -2, .5, .1, .02], "Gaussian": [1, 5, 2, 10], "Lorentzian": [1, 5, 2, 10],
        "Pseudo-Voigt": [1, 5, 2, 10, .4], "Voigt": [1, 5, 1, 1.5, 10], "Exponential decay": [1, 5, 2],
        "Double exponential decay": [1, 5, .7, 3, 4], "Exponential saturation": [8, .4],
        "Boltzmann sigmoid": [1, 9, 5, .7], "Logistic (dose response)": [1, 9, 4, 2.5], "Michaelis-Menten": [10, 2],
        "Hill": [10, 3, 2], "Power law": [2, 1.5], "Sine": [1, 3, 2.7, .5]}


@pytest.mark.parametrize("name", ft.MODELS)
def test_every_model_recovers_truth_from_its_own_guess(name):
    m = ft.MODELS[name]
    x = np.linspace(0.05, 10, 200)
    y = m.func(x, *TRUE[name])
    r = ft.fit(m, x, y, m.guess(x, y))
    assert r.predict(x) == pytest.approx(y, abs=1e-3 * np.ptp(y))


@pytest.mark.parametrize("ys", [1e-17, 1.0, 1e9])
def test_units_do_not_matter(ys):
    x = np.linspace(6400, 6700, 300)
    m = ft.MODELS["Gaussian"]
    noise = np.random.default_rng(3).normal(0, 0.1, 300)
    y = ys * (m.func(x, 2, 6563, 30, 10) + noise)
    r = ft.fit(m, x, y, m.guess(x, y))
    assert r.values[1:3] == pytest.approx([6563, 30], abs=0.5)
    assert r.values[3] / ys == pytest.approx(10, abs=0.2)
    z = m.guess(x, y)
    z[0] = 0.0  # zero start on a 1e-17 scale
    assert ft.fit(m, x, y, z).values == pytest.approx(r.values, rel=1e-4)


def test_error_bars_cover():
    """About 95 % of 95 % intervals must contain the truth."""
    m, x, hit = ft.MODELS["Gaussian"], np.linspace(0, 10, 60), 0
    for s in range(200):
        y = m.func(x, 1, 5, 2, 10) + np.random.default_rng(s).normal(0, .5, 60)
        r = ft.fit(m, x, y, [1, 5, 2, 10])
        hit += abs(r.values[2] - 2) < r.tcrit * r.errors[2]
    assert 180 <= hit <= 199


def test_fixed_degenerate_and_bad_input():
    x = np.linspace(0, 10, 50)
    r = ft.fit(ft.MODELS["Linear"], x, 1 + 2 * x, [0.0, 1], fixed=[True, False])
    assert r.values[0] == 0 and r.errors[0] == 0
    r = ft.fit(ft.custom("a*b*x"), x, 2 * x, [1, 1])
    assert any("depend" in w for w in r.warnings) and np.isnan(r.errors).all()
    with pytest.raises(ValueError):
        ft.fit(ft.MODELS["Gaussian"], x[:2], x[:2], [1, 1, 1, 1])
    with pytest.raises(ValueError):
        ft.fit(ft.MODELS["Power law"], x - 5, x, [1, .5])


@pytest.mark.parametrize("shape", ft.SHAPES)
def test_multipeak(shape):
    x = np.linspace(0, 20, 400)
    m = ft.multipeak(shape, 2)
    tail = [.5] if shape == "Pseudo-Voigt" else []
    y = m.func(x, 1, .05, 6, 1.5, 8, *tail, 13, 2, 5, *tail)
    r = ft.fit(m, x, y, m.guess(x, y))
    assert r.predict(x) == pytest.approx(y, abs=1e-3)
    area = m.derived(dict(zip(m.params, r.values)))["Area1"]
    g = np.linspace(-5000, 5000, 4_000_001)
    one = ft.SHAPES[shape][1](g, 6, 1.5, 8, *tail)
    assert area == pytest.approx(np.trapezoid(one, g), rel=2e-3)


def test_formula():
    assert fx.evaluate("2^3 + sqrt(16)", {}) == 12
    assert fx.names("col(A)*b + sin(x) + pi") == ["A", "b", "x"]
    assert list(fx.evaluate("where(A > 1, 1, 0)", {"A": np.array([0., 2.])})) == [0, 1]
    for bad in ("__import__('os').system('x')", "A.__class__", "(lambda: 1)()", "[1 for i in A]", "open('x')", "'a'*9",
                "A[0]", "1 +"):
        with pytest.raises(fx.FormulaError):
            fx.evaluate(bad, {"A": np.ones(2)})


def test_recalculate_order_cycles_and_errors():
    s = Sheet()
    a, b, c = s.add([1, 2, 3], "X"), s.add(), s.add()
    b.formula, c.formula = "col(C)+1", "A*2"
    s.recalculate()
    assert list(b.values) == [3, 5, 7]
    a.set_cells({0: "10"})
    s.recalculate()
    assert b.values[0] == 21
    c.formula = "B"
    s.recalculate()
    assert "Circular" in b.error and "Circular" in c.error
    c.formula = "nope("
    s.recalculate()
    assert c.error
    c.formula, b.formula = "i", ""
    b.values = np.array([])
    s.recalculate()
    assert list(c.values) == [1, 2, 3]


def test_cells_change_type():
    s = Sheet()
    c = s.add([1, 2])
    before = c.values
    c.set_cells({3: "x"})
    assert c.is_text and list(c.values) == ["1", "2", "", "x"]
    c.set_cells({3: ""})
    assert not c.is_text and list(c.values) == [1, 2]
    assert list(before) == [1, 2]
    c.set_cells({0: "1e-3"})
    assert c.values[0] == 1e-3


def test_sort_blanks_last():
    s = Sheet()
    a, b = s.add(["3", "", "1"]), s.add(["c", "b", "a"])
    s.sort_by(a, descending=True)
    assert list(b.values) == ["c", "a", "b"]
    s.sort_by(a)
    assert list(b.values) == ["a", "c", "b"]


@pytest.mark.parametrize("text,n,first,name", [
    ("t,v\ns,V\n0,1\n1,2\n", 2, [0, 1], "t"),
    ("# note\n# wave flux\n4000 1e-17\n4001 2e-17\n", 2, [4000, 4001], "wave"),
    ("x;y\n1,5;2,5\n2,5;3,5\n", 2, [1.5, 2.5], "x"),
    ("a\tb\tc\n1\t\t3\n4\t5\t6\n", 3, [1, 4], "a"),
    ("Instrument 7\nx,y\n1,2\n3,4\n5,6\n", 2, [1, 3, 5], "x"),
    ("1\n2\n3\n", 1, [1, 2, 3], ""),
])
def test_text_import(text, n, first, name):
    s = parse_text(text)
    assert len(s.columns) == n
    assert list(s.columns[0].values) == first
    assert s.columns[0].long_name == name


def test_text_table_keeps_all_rows():
    s = parse_text("name,city,n\nann,rome,1\nbob,oslo,2\ncy,bonn,3\n")
    assert list(s.columns[0].values) == ["ann", "bob", "cy"]
    assert s.columns[0].long_name == "name"


def test_excel_and_csv(tmp_path):
    import openpyxl
    wb = openpyxl.Workbook()
    wb.active.append(["x", "y"])
    wb.active.append([1, 2.5])
    wb.active.append([2, None])
    wb.save(tmp_path / "a.xlsx")
    s = import_file(str(tmp_path / "a.xlsx"))[0]
    assert s.columns[1].values[0] == 2.5 and np.isnan(s.columns[1].values[1])
    export_csv(s, str(tmp_path / "b.csv"))
    t = import_file(str(tmp_path / "b.csv"))[0]
    assert list(t.columns[0].values) == [1, 2] and t.columns[1].long_name == "y"


def make_project():
    p = Project()
    s = p.new_book(empty=True).sheets[0]
    x = np.linspace(0, 10, 50)
    s.add(x, "X", "Time", "s")
    s.add(np.sin(x), "Y", "Signal", "V")
    s.add(np.full(50, .1), "yErr")
    s.add(x * 2 + rng.normal(size=50), "Z")
    s.add([f"g{i % 3}" for i in range(50)], "Label")
    return p, s


def test_save_load_roundtrip(tmp_path):
    p, s = make_project()
    g = p.new_graph("double_y", 2)
    g.layers[0].plots.append(Plot("scatter", s.id, s.columns[0].id, s.columns[1].id))
    g.layers[1].y.scale = "log"
    p.new_note("hello")
    f = str(tmp_path / "t.ordx")
    p.save(f)
    q = Project.load(f)
    assert q.snapshot()[0] == p.snapshot()[0]
    for k, v in p.snapshot()[1].items():
        assert np.array_equal(q.snapshot()[1][k], v)
    (tmp_path / "bad.ordx").write_text("no")
    with pytest.raises(ValueError):
        Project.load(str(tmp_path / "bad.ordx"))


@pytest.mark.parametrize("kind", KINDS)
def test_every_plot_kind_renders(kind):
    p, s = make_project()
    c = s.columns
    g = p.new_graph()
    g.layers[0].title = "bad $x maths^{"
    for xid in (c[0].id, None, c[4].id if kind != "contour" else c[0].id):
        g.layers[0].plots.append(Plot(kind, s.id, xid, c[1].id, c[3].id, c[2].id))
    g.layers[0].plots.append(Plot(kind, "gone", None, "gone"))
    f = Figure()
    render(g, p, f)
    f.savefig("/dev/null", format="png")


@pytest.mark.parametrize("layout", ["single", "double_y", "panels"])
def test_layouts(layout):
    p, s = make_project()
    g = p.new_graph(layout, 1 if layout == "single" else 2)
    for la in g.layers:
        la.x.scale = "log"
        la.x.min = -1
        la.plots.append(Plot("line", s.id, s.columns[0].id, s.columns[1].id))
    f = Figure()
    assert len(render(g, p, f)) == len(g.layers)
    f.savefig("/dev/null", format="pdf")


def test_analysis_numbers():
    t = np.arange(0, 10, .01)
    y = 3 * np.sin(2 * np.pi * 5 * t) + 7
    out = {n: v for n, _, v in an.fft(t, y, "None", "Nothing")}
    k = np.argmax(out["Amplitude"][1:]) + 1
    assert out["Frequency"][k] == pytest.approx(5) and out["Amplitude"][k] == pytest.approx(3)
    assert out["Amplitude"][0] == pytest.approx(7)
    with pytest.raises(ValueError):
        an.fft(t**2, y, "None", "Mean")
    x = np.linspace(0, 1, 201)
    assert an.derivative(x, x**2, 1)[1][2] == pytest.approx(2 * x)
    assert an.integral(x, x)[1][2][-1] == pytest.approx(.5)
    pk = an.peaks(x, np.exp(-((x - .4) / .05) ** 2), 10)
    assert pk[0][2] == pytest.approx([.4]) and pk[2][2] == pytest.approx([.05 * 2 * np.sqrt(np.log(2))], rel=1e-2)
    g = np.linspace(0, 100, 500)
    true = 5 + .1 * g
    b = an.baseline(g, true + 40 * np.exp(-((g - 50) / 2) ** 2), 6, .001)
    assert b[1][2] == pytest.approx(true, abs=.5)


def test_every_op_runs_with_defaults_on_messy_data():
    x = np.r_[np.arange(60.), np.nan, 5]
    y = np.r_[np.sin(x[:60] / 4), 1, np.nan]
    for op in an.OPS:
        cols = op.run(x, y, **{q.name: q.default for q in op.params})
        assert all(np.isfinite(v).all() for _, _, v in cols), op.name


def test_statistics():
    a, b, c = (("a", rng.normal(0, 1, 20)), ("b", rng.normal(1, 1, 25)), ("c", rng.normal(2, 1, 20)))
    for name, f in an.STATS.items():
        if f:
            assert f([a, b])
    assert f"{stats.f_oneway(a[1], b[1], c[1]).pvalue:.4g}" in an.anova([a, b, c])
    with pytest.raises(ValueError):
        an.ttest([a])


def test_region_integral_and_equivalent_width():
    import numpy as np
    from ordinate.core import region
    x = np.linspace(-10, 10, 4001)
    line = np.exp(-x**2 / 2)
    out, *_ = region.integrate(x, 2 - line, -8, 8)
    assert out["Area"] == pytest.approx(-np.sqrt(2 * np.pi), rel=1e-5)
    assert out["FWHM"] == pytest.approx(2.354820, rel=1e-4)
    assert out["Equivalent width"] == pytest.approx(np.sqrt(2 * np.pi) / 2, rel=1e-5)
    assert out["Centroid"] == pytest.approx(0, abs=1e-6)
    out, *_ = region.integrate(x, x * 0 + 3, -1.0003, 1.0003, "Zero")
    assert out["Area"] == pytest.approx(6.0018)


# -- robust fitting and the Peak Analyzer ---------------------------------------------
@pytest.mark.parametrize("kind", ["huber", "tukey"])
def test_robust_fit(kind):
    from ordinate.core import fitting
    rng = np.random.default_rng(0)
    x = np.linspace(0, 10, 60)
    y = 1 + 2 * x + rng.normal(0, .2, 60)
    y[[5, 20, 50]] += 40
    m = fitting.MODELS["Linear"]
    r = fitting.fit(m, x, y, [0, 1], robust=kind)
    plain = fitting.fit(m, x, y, [0, 1])
    assert np.all(np.abs(r.values - [1, 2]) < 4 * r.errors) and r.errors[0] < plain.errors[0] / 5
    assert (r.robust[[5, 20, 50]] < .1).all() and (r.robust < .1).sum() == 3
    assert "Robust" in r.report("")


def _three(seed=0, shift=0.0, third=4.0):
    from ordinate.core import fitting as ft
    x = np.linspace(0, 100, 501)
    y = 3 + .02 * x + ft.gauss(x, 30 + shift, 6, 10) + ft.gauss(x, 38 + shift, 5, 6) + ft.gauss(x, 70, 9, third)
    return x, y + np.random.default_rng(seed).normal(0, .1, len(x))


def _recipe(**kw):
    from ordinate.core import peaks
    return {**peaks.DEFAULT, "smooth": 9, "base": {**peaks.DEFAULT["base"], "method": "fit_line"}, **kw}


def test_peaks_gaussian():
    from ordinate.core import peaks
    x, y = _three()
    r = peaks.analyze(_recipe(), x, y)
    k = np.sqrt(np.pi / np.log(2)) / 2
    for row, (c, w, h) in zip(r.rows, [(30, 6, 10), (38, 5, 6), (70, 9, 4)], strict=True):
        for n, true in (("Center", c), ("FWHM", w), ("Height", h), ("Area", w * h * k)):
            assert abs(row[n] - true) < 4.5 * row[n + " error"], n
            assert 0 < row[n + " error"] < 0.1 * true
    assert sum(q["Area %"] for q in r.rows) == pytest.approx(100)


def test_peaks_options():
    from ordinate.core import peaks
    x, y = _three()
    whole = peaks.analyze(_recipe(shape=peaks.INTEGRATE), x, y).rows
    assert whole[2]["Area"] == pytest.approx(38.3, rel=.1)
    for shape in peaks.SHAPES:
        for m in peaks.BASELINES:
            b = {**peaks.DEFAULT["base"], "method": m, "anchors": peaks.suggest_anchors(x, y)}
            assert len(peaks.analyze(_recipe(shape=shape, base=b), x, y).rows) == 3
    r = peaks.analyze(_recipe(share=True), x, y)
    assert len({round(q["FWHM"], 9) for q in r.rows}) == 1
    held = peaks.analyze(_recipe(peaks=[{"xc": 31.0, "hold": ["xc"]}, {"xc": 38.0}, {"xc": 70.0}]), x, y).rows[0]
    assert held["Center"] == 31 and held["Center error"] == 0
    down = peaks.analyze(_recipe(direction="down"), x, 20 - y)
    assert [q["Height"] < 0 and q["Equivalent width"] > 0 for q in down.rows] == [True] * 3
    spike = y.copy()
    spike[280] += 15
    assert len(peaks.find(_recipe(), x, spike - 3)) == 3
    with pytest.raises(ValueError, match="No peaks"):
        peaks.analyze(_recipe(), x, 0 * x)


def test_peaks_unsorted_gaps():
    from ordinate.core import peaks
    x, y = _three()
    a = peaks.analyze(_recipe(), x, y).rows
    o = np.random.default_rng(1).permutation(len(x))
    x2, y2 = np.append(x[o], 5), np.append(y[o], np.nan)
    b = peaks.analyze(_recipe(), x2, y2).rows
    assert [q["Area"] for q in b] == pytest.approx([q["Area"] for q in a])


def test_peaks_live_and_batch(tmp_path):
    import json
    from ordinate.core import batch, operations, peaks
    from ordinate.core.model import Project
    pr = Project()
    s = pr.new_book().sheets[0] if not pr.books else pr.books[0].sheets[0]
    while len(s.columns) < 2:
        s.add()
    x, y = _three(third=0)
    s.columns[0].values, s.columns[1].values = x, y
    p = _recipe(refind=True)
    op = operations.add_peaks(pr, peaks.analyze(p, x, y), p, s, s.columns[0], s.columns[1])
    json.dumps(op.params)
    assert len(op.rows) == 2
    s.columns[1].values = _three(shift=5)[1]
    pr.recalculate()
    assert len(op.rows) == 3 and not op.error
    sheet, ids = op.outputs[1]
    assert len(ids) == 6 and all(pr.sheet(sheet).column(c).owner == op.id for c in ids)
    s.columns[1].values = y
    pr.recalculate()
    assert len(pr.sheet(sheet).column(ids[5]).values) == 0
    f = str(tmp_path / "a.ordx")
    pr.save(f)
    pr = Project.load(f)
    files = []
    for k in range(2):
        files.append(str(tmp_path / f"d{k}.csv"))
        np.savetxt(files[-1], np.transpose(_three(k, shift=k)), delimiter=",", header="x,y", comments="")
    book, bad = batch.run(pr, pr.books[0].id, files)
    assert not bad
    cols = {c.long_name: c for c in book.sheets[0].columns}
    assert cols["Center 1"].values.tolist() == pytest.approx([30, 31], abs=.1)
    assert cols["Number of peaks"].values.tolist() == [3, 3]


# -- panels, new graph types, worksheet tools ------------------------------------------
def _book():
    from ordinate.core.model import Project
    pr = Project()
    s = pr.new_book().sheets[0]
    x = np.linspace(0, 10, 50)
    s.columns[0].values = x
    s.columns[0].long_name = "T"
    s.columns[1].values = np.sin(x)
    s.add(np.cos(x))
    return pr, s


def _draw(g, pr):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from ordinate.core.render import render
    fig = Figure(figsize=(g.width, g.height))
    FigureCanvasAgg(fig)
    axes = render(g, pr, fig)
    fig.canvas.draw()
    return axes, fig


def _graph(pr, s, kind="line", cols=(1,)):
    from ordinate.core.model import Plot
    g = pr.new_graph()
    g.layers[0].plots = [Plot(kind, s.id, s.columns[0].id, s.columns[k].id) for k in cols]
    return g


def test_combine_graphs(tmp_path):
    from ordinate.core.model import Plot, Project, Shape
    pr, s = _book()
    a, b, c = _graph(pr, s), _graph(pr, s, "scatter"), _graph(pr, s)
    b.add_right_y().plots.append(Plot("line", s.id, s.columns[0].id, s.columns[2].id))
    a.add_inset().plots.append(Plot("line", s.id, s.columns[0].id, s.columns[2].id))
    a.objects.append(Shape("text", 5, 0, 5, 0, "data", a.layers[0].id, "hi"))
    g = pr.combine([a, b, c], 99)
    g.letters = True
    assert g.columns == 3 and len(g.boxes()) == 3 and len(g.boxes()[1]) == 2 and g.layers[-1].inset
    assert g.objects[0].layer_id == g.layers[0].id != a.layers[0].id
    ids = [la.id for x in pr.graphs for la in x.layers] + [p.id for x in pr.graphs for la in x.layers for p in la.plots]
    assert len(ids) == len(set(ids))
    pr.save(str(tmp_path / "p.ordx"))
    pr = Project.load(str(tmp_path / "p.ordx"))
    g = pr.item(g.id)
    axes, _ = _draw(g, pr)
    p = [ax.get_position() for ax in axes]
    assert p[0].x1 < p[1].x0 and p[1].x1 < p[3].x0 and p[1].bounds == p[2].bounds and abs(p[0].y0 - p[3].y0) < .02
    g.arrange(1, True)
    axes, _ = _draw(g, pr)
    p = [ax.get_position() for ax in axes]
    assert p[0].y0 > p[1].y1 - .02 and p[1].y0 > p[3].y1 - .02 and abs(p[0].x0 - p[3].x0) < .01
    assert axes[0].get_shared_x_axes().joined(axes[0], axes[3]) and axes[0].get_xlabel() == "" != axes[3].get_xlabel()
    g.remove_layer(g.layers[0])
    g.remove_layer(g.boxes()[-1][0])
    assert g.layout == "double_y" and _draw(g, pr)


def test_panels_add_split_remove():
    pr, s = _book()
    g = _graph(pr, s, cols=(1, 2))
    g.split()
    assert [len(la.plots) for la in g.layers] == [1, 1] and g.share_x
    g.add_panel()
    g.arrange(2, True, True)
    assert len(_draw(g, pr)[0]) == 3
    g.add_right_y(g.layers[1])
    assert [len(b) for b in g.boxes()] == [1, 2, 1] and _draw(g, pr)
    g.remove_layer(g.layers[2])
    assert [len(b) for b in g.boxes()] == [1, 1, 1]
    g.remove_layer(g.layers[2])
    g.remove_layer(g.layers[1])
    assert g.layout == "single"
    with pytest.raises(ValueError):
        g.remove_layer(g.layers[0])
    with pytest.raises(ValueError):
        g.arrange(2)


@pytest.mark.parametrize("kind", ["contour", "heatmap", "bubble", "colormap", "scatter3d", "line3d", "surface", "polar", "polarscatter"])
@pytest.mark.parametrize("data", ["grid", "scattered", "bad"])
def test_new_graph_types(kind, data):
    from ordinate.core.render import plots_for
    pr, s = _book()
    rng = np.random.default_rng(0)
    X, Y = np.meshgrid(np.linspace(1, 3, 12), np.linspace(-2, 2, 9))
    x, y = (X.ravel(), Y.ravel()) if data == "grid" else rng.uniform(1, 3, (2, 80)) if data == "scattered" else (np.ones(5), np.ones(5))
    z = x * y if data != "bad" else np.full(5, np.nan)
    if data == "scattered":
        z[3] = np.nan
    for c, v in zip(s.columns, (x, y, z)):
        c.values = v
    g = pr.new_graph()
    g.layers[0].plots = plots_for(s, [], kind)
    for scale, rect in (("linear", None), ("log", [.1, .1, .7, .8])):
        g.layers[0].z.scale, g.layers[0].rect = scale, rect
        axes, _ = _draw(g, pr)
    assert axes[0].name == {"p": "polar"}.get(kind[0], "3d" if kind in ("scatter3d", "line3d", "surface") else "rectilinear")


def test_grid_keeps_values():
    from ordinate.core.render import to_grid
    X, Y = np.meshgrid([0.1, 0.2, 0.30000000000000004], [5.0, 6.0])
    x, y, m = to_grid(X.ravel()[::-1], Y.ravel()[::-1], (X * Y).ravel()[::-1])
    assert np.allclose(x, [.1, .2, .3]) and np.allclose(m, X * Y)


@pytest.mark.parametrize("scale", ["linear", "log"])
def test_axis_break(scale):
    pr, s = _book()
    g = _graph(pr, s)
    a = g.layers[0].x
    a.scale, a.min, a.max, a.break_from, a.break_to = scale, 1, 1000, 10, 500
    ax = _draw(g, pr)[0][0]
    px = lambda v: ax.transData.transform((v, 0))[0]
    assert 0 < px(500) - px(10) < .05 * ax.bbox.width and px(1) < px(5) < px(10) < px(700) < px(1000)
    assert px(1) == pytest.approx(ax.bbox.x0) and px(1000) == pytest.approx(ax.bbox.x1)
    assert ax.transData.inverted().transform((px(700), 100))[0] == pytest.approx(700)
    assert not any(10 < t < 500 for t in ax.get_xticks())
    a.break_to = 5000  # reaches past the end: ignored
    assert _draw(g, pr)


def test_filter(tmp_path):
    from ordinate.core import operations
    from ordinate.core.model import Project
    pr, s = _book()
    s.add(["a", "b"] * 25, "Label")
    x, y = s.columns[:2]
    op = operations.add_analysis(pr, "Find peaks", {p.name: p.default for p in operations._op("Find peaks").params}, s, x, y)
    n = len(pr.sheet(op.outputs[0][0]).columns[0].values)
    s.filters = [{"col": x.id, "op": "lt", "a": "3"}, {"col": s.columns[3].id, "op": "eq", "a": "a"}]
    pr.recalculate()
    ok = np.isfinite(y.usable())
    assert ok.sum() == sum((v < 3) and i % 2 == 0 for i, v in enumerate(x.values)) and np.isfinite(y.values).all()
    assert len(pr.sheet(op.outputs[0][0]).columns[0].values) < n
    g = _graph(pr, s)
    axes, fig = _draw(g, pr)
    assert len(axes[0].lines[0].get_xdata()) == ok.sum()
    assert len(next(iter(fig.parts["points"].values()))[1]) == 50
    pr.save(str(tmp_path / "f.ordx"))
    again = Project.load(str(tmp_path / "f.ordx"))
    assert np.array_equal(np.isfinite(again.books[0].sheets[0].columns[1].usable()), ok)
    test = {"gt": ("5", ""), "ge": ("5", ""), "le": ("5", ""), "between": ("2", "4"), "outside": ("4", "2"), "ne": ("0", ""), "has": ("1", ""),
            "hasnot": ("1", ""), "filled": ("", ""), "blank": ("", "")}
    for k, (a, b) in test.items():
        s.filters = [{"col": x.id, "op": k, "a": a, "b": b}]
        s.apply_filter()
    assert np.isnan(y.usable()).all()  # none is blank
    s.filters = [{"col": x.id, "op": "gt", "a": "abc"}]
    with pytest.raises(ValueError):
        s.apply_filter()
    s.filters = []
    s.apply_filter()
    assert np.isfinite(y.usable()).all()


def test_worksheet_tools():
    from ordinate.core import worksheet as w
    pr, s = _book()
    b = pr.books[0]
    t = w.transpose(b, s)
    assert len(t.columns) == 51 and t.columns[1].values[1] == 1 and list(t.columns[0].values) == ["B", "C"]
    s.columns[1].long_name, s.columns[2].long_name = "100", "200"
    k = w.stack(b, s, s.columns[1:])
    assert [c.role for c in k.columns] == ["X", "Y", "Z"] and len(k.columns[2].values) == 100 and k.columns[1].values[99] == 200
    s.filters = [{"col": s.columns[0].id, "op": "lt", "a": "1"}]
    s.apply_filter()
    assert len(w.stack(b, s, s.columns[1:]).columns[0].values) == 10
    p, q = b.add_sheet("p"), b.add_sheet("q")
    p.add([1, 2, 3, ""], "X", "id"), p.add(["a", "b", "c", "d"], "Label", "name")
    q.add([2, 2, 5, 1], "X", "id"), q.add([20, 21, 50, 10], "Y", "value")
    get = lambda keep: [list(map(str, c.values)) for c in w.join(b, p, q, p.columns[0], q.columns[0], keep).columns]
    assert get("left") == [["1.0", "2.0", "2.0", "3.0", "nan"], ["a", "b", "b", "c", "d"], ["10.0", "20.0", "21.0", "nan", "nan"]]
    assert get("both")[2] == ["10.0", "20.0", "21.0"]
    assert get("all")[0][-1] == "5.0" and get("all")[2][-1] == "50.0"
    r = w.append(b, p, q)
    assert [c.long_name for c in r.columns] == ["id", "name", "value"] and all(len(c.values) == 8 for c in r.columns)


def _drawn(project, graph):
    fig = Figure()
    return render(graph, project, fig), fig


def test_error_bars_x_and_asymmetric():
    from ordinate.core.render import plots_for
    pr = Project()
    s = pr.new_book(empty=True).sheets[0]
    for v, r in (([1., 2, 3], "X"), ([.1, .2, .3], "xErr"), ([5., 6, 7], "Y"), ([1., 1, 1], "yErr-"), ([2., 2, 2], "yErr+")):
        s.add(np.array(v), r)
    p, = plots_for(s, [], "scatter")
    assert [p.xerr_id, p.yerr_lo_id, p.yerr_hi_id, p.yerr_id] == [s.columns[1].id, s.columns[3].id, s.columns[4].id, None]
    g = pr.new_graph("single", 1)
    g.layers[0].plots.append(p)
    ax = _drawn(pr, g)[0][0]
    segs = [tuple(map(tuple, seg)) for c in ax.collections for seg in c.get_segments()]
    assert ((1, 4), (1, 7)) in segs and ((.9, 5), (1.1, 5)) in segs


def test_dates_import_type_convert(tmp_path):
    from ordinate.core import dates
    s = parse_text("when,v\n2026-01-01,1\n2026-01-02 12:00,2\n")
    c = s.columns[0]
    assert c.date == "date" and np.diff(c.values) == pytest.approx([1.5])
    c.set_cells({2: "2026-02-01"})
    assert c.date and c.text(2) == "2026-02-01"
    export_csv(s, str(tmp_path / "a.csv"))
    assert np.array_equal(import_file(str(tmp_path / "a.csv"))[0].columns[0].values[:2], c.values[:2])
    a = parse_text("d,v\n01/02/2026,1\n03/04/2026,2\n").columns[0]     # could be either way round
    assert a.is_text and not a.date
    with pytest.raises(ValueError, match="which number is the day"):
        dates.convert(a, "auto")
    dates.convert(a, "mdy")
    assert a.text(0) == "2026-01-02"
    j = Sheet("x").add(np.array([2440587.5, 2440588.5]))
    dates.convert(j, "jd")
    assert j.text(1) == "1970-01-02"
    assert parse_text("ra,v\n12:30:01,1\n13:00:02,2\n").columns[0].date == ""


def test_axis_formats_and_second_scale():
    pr = Project()
    s = pr.new_book(empty=True).sheets[0]
    x, y = s.add(np.linspace(1, 8, 50), "X"), s.add(np.linspace(0, 1, 50))
    g = pr.new_graph("single", 1)
    la = g.layers[0]
    la.plots.append(Plot(sheet_id=s.id, x_id=x.id, y_id=y.id))
    la.y.format, la.y.decimals = "percent", 1
    la.x.second, la.x.second_label, la.x.angle = "12/x", "Wave", 45
    axes, fig = _drawn(pr, g)
    fig.canvas.draw()
    assert any(t.get_text().endswith("0%") for t in axes[0].get_yticklabels())
    sec = axes[0].child_axes[0]
    for tick, label in zip(sec.get_xticks(), sec.get_xticklabels()):
        assert 12 / tick == pytest.approx(float(label.get_text()), rel=1e-2)
    la.x.second = "(x-4)^2"
    _drawn(pr, g)


def test_find_and_replace_core():
    from ordinate.core import worksheet as ws
    s = Sheet("s")
    n, t = s.add(np.array([1000., 2, 10])), s.add(np.array(["Alpha", "beta", "ALPHABET"]))
    assert ws.find(s, "1e3", [n], whole=True) == [(n, [0])]
    assert ws.find(s, "alpha", s.columns) == [(t, [0, 2])]
    assert ws.find(s, "alpha", s.columns, case=True) == []
    assert ws.replaced("a.b a.b", "A.B", r"\1") == r"\1 \1"


def _decays():
    r, x = np.random.default_rng(0), np.linspace(0, 10, 60)
    return [(x, .5 + a * np.exp(-x / 2.5) + r.normal(0, .05, 60), None) for a in (1, 3, 8)]


def test_global_fit():
    from ordinate.core import globalfit as gf
    m, sets, names = ft.MODELS["Exponential decay"], _decays(), ["a", "b", "c"]
    r = gf.fit(m, sets, names, [True, False, True])
    assert len(r.whole.values) == 5 and r.whole.dof == 175
    assert abs(r.parts[0].values[2] - 2.5) < 4 * r.parts[0].errors[2] and len({p.values[2] for p in r.parts}) == 1
    assert [p.values[1] for p in r.parts] == pytest.approx([1, 3, 8], abs=.15)
    # against scipy
    X = np.arange(180.)
    f = lambda i, y0, t, *A: np.concatenate([y0 + a * np.exp(-sets[0][0] / t) for a in A])
    v, c = optimize.curve_fit(f, X, np.concatenate([s[1] for s in sets]), [.4, 2, 1, 1, 1])
    got = r.parts[0]
    assert [got.values[0], got.values[2]] == pytest.approx(v[:2], rel=1e-5)
    assert [got.errors[0], got.errors[2]] == pytest.approx(np.sqrt(np.diag(c))[:2], rel=1e-3)
    alone = gf.fit(m, sets, names, [False] * 3)      # nothing shared: the same as fitting each alone
    for p, s in zip(alone.parts, sets):
        assert p.values == pytest.approx(ft.fit(m, s[0], s[1], p.values).values, rel=1e-5)
    assert "about as well" in r.test and "differ" in gf.fit(m, sets, names, [True, True, True]).test
    k = gf.fit(m, sets, names, [False] * 3, [0.5, None, None], [True, False, False])
    assert all(p.values[0] == .5 and p.errors[0] == 0 for p in k.parts)
    with pytest.raises(ValueError, match="fixed"):
        gf.fit(m, sets, names, [False] * 3, None, [True, False, False])


def test_global_fit_is_live(tmp_path):
    from ordinate.core import batch, operations as ops
    pr = Project()
    s = pr.new_book(empty=True).sheets[0]
    cols = []
    for x, y, _ in _decays():
        cols.append((s.add(x, "X"), s.add(y)))
    par = {"sets": [[s.id, x.id, y.id, None, y.name] for x, y in cols], "kind": "Exponential decay", "shared": [True, False, True]}
    op = ops.add_global(pr, ops.run_global(par, [a for x, y in cols for a in (x.values, y.values, None)]), par)
    table = pr.sheet(op.outputs[0][0])
    assert [c.long_name for c in table.columns][:3] == ["Data set", "y0", "y0 error"]
    before = table.columns[3].values.copy()
    cols[0][1].values = cols[0][1].values * 2
    pr.recalculate()
    assert not op.error and table.columns[3].values[0] != before[0]
    pr.save(str(tmp_path / "p.ordx"))
    q = Project.load(str(tmp_path / "p.ordx"))
    q.recalculate()
    assert q.operations[0].kind == "global" and not q.operations[0].error
    assert batch.recipes(pr, pr.books[0]) == [] and batch.roots(pr, pr.books[0]) == []
    s.columns.remove(cols[1][1])
    pr.recalculate()
    assert "deleted" in op.error


def test_compare_functions():
    from ordinate.core import compare as cp
    x = np.linspace(0, 10, 80)
    y = 1 + 2 * x + np.random.default_rng(3).normal(0, .4, 80)
    names = ["Linear", "Polynomial, order 2", "Gaussian", "Sine"]
    out = cp.compare([cp.Candidate(k) for k in names] + [cp.Candidate("c", expr="a*x"), cp.Candidate("c", expr="q*nothing(")], x, y)
    assert out[0].kind == "Linear" and sum(c.weight for c in out) == pytest.approx(1) and out[-1].problem
    a, b = (next(c for c in out if c.kind == k).result for k in names[:2])
    f = (a.chi2 - b.chi2) / (b.chi2 / 77)
    assert f"p = {stats.f.sf(f, 1, 77):.4g}, not worth it" in cp.f_tests(out)[0]
    n, k = 80, 3
    assert out[0].aicc == pytest.approx(n * np.log(a.chi2 / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1))
    assert cp.compare([cp.Candidate("Linear")], x[:3], y[:3])[0].problem


def _grouped():
    pr = Project()
    s = pr.new_book(empty=True).sheets[0]
    r = np.random.default_rng(1)
    s.add(np.repeat(["a", "b", "c"], 20), "X", "Drug")
    s.add(np.tile(["m", "f"], 30), "Label", "Sex")
    s.add(np.concatenate([r.normal(m, 1, 20) for m in (5, 5, 9)]), "Y", "Effect")
    return pr, s


@pytest.mark.parametrize("kind", ["box", "violin", "meanbar", "strip"])
def test_grouped_statistics(kind):
    from ordinate.core.render import plots_for
    pr, s = _grouped()
    for cols, n_legend in (([], 0), (s.columns, 2)):
        plots = plots_for(s, cols, kind)
        assert [p.group_id for p in plots] == [s.columns[0].id] and bool(plots[0].split_id) == bool(n_legend)
        g = pr.new_graph("single", 1)
        g.layers[0].plots += plots
        g.layers[0].signif = "welch"
        axes, fig = _drawn(pr, g)
        assert [t.get_text() for t in axes[0].get_xticklabels()] == ["a", "b", "c"]
        assert axes[0].get_xlabel() == "Drug" and axes[0].get_ylabel() == "Effect"
        stars = [t.get_text() for t in axes[0].texts if t.get_text().startswith("*")]
        assert stars == (["***", "***"] if not n_legend else [])
        leg = axes[0].get_legend()
        assert (len(leg.get_texts()) if leg else 0) == n_legend
    # masked and missing values are left out
    s.columns[2].values = np.where(np.arange(60) < 20, np.nan, s.columns[2].values)
    assert [t.get_text() for t in _drawn(pr, pr.graphs[0])[0][0].get_xticklabels()] == ["b", "c"]


def test_mean_bars_and_ungrouped_names():
    from ordinate.core.render import plots_for
    pr = Project()
    s = pr.new_book(empty=True).sheets[0]
    a, b = s.add(np.array([1., 2, 3, 4]), "Y", "same"), s.add(np.array([2., 4, 6, 8]), "Y", "same")
    g = pr.new_graph("single", 1)
    g.layers[0].plots += plots_for(s, [a, b], "meanbar")
    ax = _drawn(pr, g)[0][0]
    assert [p.get_height() for p in ax.patches] == [2.5, 5] and len(ax.get_xticks()) == 2
    for how, half in (("sd", a.values.std(ddof=1)), ("sem", stats.sem(a.values)), ("ci", stats.sem(a.values) * stats.t.ppf(.975, 3))):
        g.layers[0].plots[0].spread = how
        seg = _drawn(pr, g)[0][0].collections[0].get_segments()[0]
        assert seg[1][1] - seg[0][1] == pytest.approx(2 * half)
