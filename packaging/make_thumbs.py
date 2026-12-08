"""Draws the pictures of the New graph window with Ordinate itself. Run:  uv run python packaging/make_thumbs.py"""
import base64
import io
import os

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ordinate.core.model import Project
from ordinate.core.render import PALETTE, plots_for, render
from ordinate.ui.main_window import PANELS

rng = np.random.default_rng(3)


def picture(kind, layout="single"):
    pr = Project()
    s = pr.new_book(empty=True).sheets[0]
    if kind in ("heatmap", "contour", "surface"):
        X, Y = np.meshgrid(np.linspace(-2, 2, 40), np.linspace(-2, 2, 40))
        for v, r in ((X, "X"), (Y, "Y"), (np.exp(-X**2 - Y**2) + .6 * np.exp(-((X - 1.2)**2 + (Y - 1)**2) * 3), "Z")):
            s.add(v.ravel(), r)
    elif kind in ("bubble", "colormap", "scatter3d"):
        x = rng.uniform(0, 10, 26)
        y = x + rng.normal(0, 1.8, 26)
        for v, r in ((x, "X"), (y, "Y"), (rng.uniform(2, 10, 26), "Z")):
            s.add(v, r)
    elif kind == "line3d":
        t = np.linspace(0, 16, 200)
        for v, r in ((np.cos(t), "X"), (np.sin(t), "Y"), (t, "Z")):
            s.add(v, r)
    elif kind in ("polar", "polarscatter"):
        t = np.linspace(0, 360, 200 if kind == "polar" else 40)
        s.add(t, "X")
        s.add(1 + np.cos(np.radians(t) * 4))
    elif kind in ("histogram", "box", "violin", "meanbar", "strip"):
        for k in range(1 if kind == "histogram" else 3):
            s.add(rng.normal(k + (4 if kind == "meanbar" else 0), 1 + k * .3, 16 if kind in ("meanbar", "strip") else 300))
    elif kind == "column":
        s.add(np.arange(5), "X")
        s.add([3, 5, 4, 7, 6])
    else:
        x = np.linspace(0, 10, 12 if kind in ("scatter", "line+symbol", "step") else 120)
        s.add(x, "X")
        s.add(np.sin(x * .7) + 2)
        if layout != "single" or kind == "line":
            s.add((np.cos(x * .9) + 2) * (40 if layout == "double_y" else 1))
        if layout in ("panels", "grid"):
            s.add(np.exp(-x / 4))
        if layout == "grid":
            s.add(np.sqrt(x))
    plots = plots_for(s, [], kind)
    n = 1 if layout == "single" else 2 if layout == "double_y" else len(plots)
    g = pr.new_graph("panels" if layout in PANELS else layout, n)
    for k, p in enumerate(plots):
        p.color, p.line_width, p.marker_size = PALETTE[k], 2.4, 7 if kind != "bubble" else 5
        g.layers[min(k, n - 1)].plots.append(p)
    if layout in PANELS:
        g.arrange(*PANELS[layout](n))
    g.width, g.height, g.font_size = 2.4, 1.8, 1
    for la in g.layers:
        la.legend = la.x.show_label = la.y.show_label = la.z.show_label = False
        la.x.tick_dir = la.y.tick_dir = "none"
        la.x.numbers = la.y.numbers = False
    fig = Figure(figsize=(2.4, 1.8), facecolor="white")
    FigureCanvasAgg(fig)
    for ax in render(g, pr, fig):
        if ax.name != "rectilinear":
            ax.set_xticklabels([])
            ax.set_yticklabels([])
        if ax.name == "3d":
            ax.set_zticklabels([])
    for ax in fig.axes:  # colour scales
        ax.tick_params(labelleft=False, labelright=False, labelbottom=False)
        if ax.get_label() == "<colorbar>":
            ax.remove()
    buf = io.BytesIO()
    fig.savefig(buf, dpi=100)
    return buf.getvalue()


from ordinate.ui.gallery import GROUPS  # noqa: E402

out = {}
for group in GROUPS.values():
    for _, kind, layout in group:
        out[kind if layout == "single" else layout] = picture(kind, layout)
path = os.path.join(os.path.dirname(__file__), "..", "src", "ordinate", "ui", "thumbs.py")
with open(path, "w") as fh:
    fh.write('"""Made by packaging/make_thumbs.py."""\nTHUMBS = {\n')
    for k, v in out.items():
        fh.write(f'    "{k}": "{base64.b64encode(v).decode()}",\n')
    fh.write("}\n")
print(len(out), os.path.getsize(path))
