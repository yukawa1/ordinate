"""Draw a Graph into a matplotlib Figure. No GUI code: also used for export and tests."""
from __future__ import annotations

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.mathtext import MathTextParser
from matplotlib.patches import Ellipse, FancyArrowPatch, Patch, Rectangle
from matplotlib import colors as mcolors
from matplotlib import dates as mdates
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, EngFormatter, FixedFormatter, FixedLocator, FuncFormatter, LogFormatterSciNotation, MaxNLocator, MultipleLocator, NullLocator, ScalarFormatter
from scipy.interpolate import griddata
from scipy.stats import mannwhitneyu, ttest_ind
from scipy.stats import t as tdist

from .formula import FormulaError, evaluate
from .model import Graph, Layer, Plot, Project, Shape

mpl.rcParams["agg.path.chunksize"] = 10000
mpl.rcParams["svg.fonttype"] = "none"
mpl.rcParams["pdf.fonttype"] = 42

# Okabe-Ito order: distinguishable with colour-vision deficiency.
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#8C6D31"]
KINDS = {"line": "Line", "scatter": "Scatter", "line+symbol": "Line + symbol", "step": "Step", "area": "Area",
         "column": "Column", "histogram": "Histogram", "box": "Box", "violin": "Violin", "meanbar": "Mean with error bars", "strip": "Data points", "contour": "Contour (XYZ)",
         "band": "Band", "heatmap": "Heatmap (XYZ)", "bubble": "Bubble", "colormap": "Color-mapped scatter", "polar": "Polar line",
         "polarscatter": "Polar scatter", "scatter3d": "3D scatter", "line3d": "3D line", "surface": "3D surface"}
STAT = ("box", "violin", "meanbar", "strip")   # one shape for each group of values
POLAR = ("polar", "polarscatter")
THREE = ("scatter3d", "line3d", "surface")
XYZ = ("contour", "heatmap", "bubble", "colormap", *THREE)     # plot types that need a third column
# Plot types whose points can be read off or masked one by one.
POINTS = ("line", "scatter", "line+symbol", "step", "area", "column", "bubble", "colormap")
_math = MathTextParser("agg")


def safe_text(s: str) -> str:
    """Text as typed if it is valid maths markup, otherwise with $ shown literally."""
    if "$" in s:
        try:
            _math.parse(s)
        except Exception:
            return s.replace("$", r"\$")
    return s


def plot_label(p: Plot, project: Project) -> str:
    if p.label:
        return p.label
    sheet = project.sheet(p.sheet_id)
    col = sheet.column(p.y_id) if sheet else None
    return col.label if col else "missing data"


def _resolve(p: Plot, project: Project):
    sheet = project.sheet(p.sheet_id)
    y = sheet.column(p.y_id) if sheet else None
    if y is None:
        return None
    x = sheet.column(p.x_id) if p.x_id else None
    if p.x_id and x is None:
        return None
    xv = np.arange(1, len(y.values) + 1, dtype=float) if x is None else (x.values if x.is_text else x.numbers())
    yv = y.numbers()
    get = lambda i: sheet.column(i).numbers() if i and sheet.column(i) else None
    z = get(p.z_id)
    errs = {k: v for k in ERR if (v := get(getattr(p, k + "_id"))) is not None} if p.kind in ERRORS else {}
    n = min([len(xv), len(yv)] + ([len(z)] if z is not None else []))
    if p.kind in ("histogram", *STAT):
        n = len(yv)
        xv = np.arange(n)
    # A point without an error is still a point.
    errs = {k: np.concatenate([np.abs(e[:n]), np.full(max(0, n - len(e)), np.nan)]) for k, e in errs.items()}
    return xv[:n], yv[:n], errs, z[:n] if z is not None else None, x, y


ERRORS = ("line", "scatter", "line+symbol", "column")
ERR = ("yerr", "yerr_lo", "yerr_hi", "xerr", "xerr_lo", "xerr_hi")


def _error(errs: dict, which: str):
    """Error bars in the form matplotlib wants: one size, or sizes downwards and upwards."""
    lo, hi = errs.get(which + "_lo"), errs.get(which + "_hi")
    if lo is None and hi is None:
        return errs.get(which)
    both = errs.get(which)
    some = lo if lo is not None else hi
    rest = both if both is not None else np.zeros(len(some))
    return np.nan_to_num(np.array([lo if lo is not None else rest, hi if hi is not None else rest]))


def axis_date(layer: Layer, project: Project, which: str) -> str:
    """"date" or "time" if this axis shows dates."""
    for p in layer.plots:
        s = project.sheet(p.sheet_id)
        c = s.column(p.x_id if which == "x" else p.y_id) if s and (which != "x" or p.x_id) else None
        if c is not None and c.date and p.kind not in ("histogram", *STAT):
            return c.date
    return ""


def _power(v, decimals):
    if v == 0:
        return "0"
    m, e = f"{v:.{decimals}e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def _format(ruler, axis) -> None:
    d = axis.decimals
    if axis.format == "decimal" or (axis.format == "auto" and d >= 0):
        ruler.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.{d}f}" if d >= 0 else f"{v:.10f}".rstrip("0").rstrip(".")))
    elif axis.format == "sci":
        def sci(v, _):
            if d >= 0:
                return _power(v, d)
            best = next((k for k in range(5) if abs(float(f"{v:.{k}e}") - v) <= abs(v) * 1e-9), 4)
            return _power(v, best)
        ruler.set_major_formatter(FuncFormatter(sci))
    elif axis.format == "eng":
        ruler.set_major_formatter(EngFormatter(places=d if d >= 0 else None, sep=" "))
    elif axis.format == "percent":
        ruler.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.{d}f}%" if d >= 0 else f"{100 * v:.6g}%"))


def _ticks(ax, which: str, axis, date: str, plain: bool) -> None:
    """Look of the ticks and numbers of one axis. plain: numbers, not categories."""
    ruler = getattr(ax, f"{which}axis")
    if date and axis.scale != "log":
        where = mdates.AutoDateLocator()
        if not (axis.step and axis.step > 0):
            ruler.set_major_locator(where)
        ruler.set_minor_locator(NullLocator())
        ruler.set_major_formatter(mdates.ConciseDateFormatter(where, show_offset=date != "time"))
    elif plain:
        _format(ruler, axis)
    if not axis.minor:
        ruler.set_minor_locator(NullLocator())
    look: dict = {}
    if axis.tick_dir == "none":
        look["length"] = 0
    elif axis.tick_dir != "in":
        look["direction"] = axis.tick_dir
    if axis.tick_len > 0 and axis.tick_dir != "none":
        ax.tick_params(axis=which, which="minor", length=axis.tick_len * 0.6)
        ax.tick_params(axis=which, which="major", length=axis.tick_len)
    if look:
        ax.tick_params(axis=which, which="both", **look)
    if axis.tick_size > 0:
        ax.tick_params(axis=which, labelsize=axis.tick_size)
    if axis.angle:
        ax.tick_params(axis=which, labelrotation=axis.angle)
    if not axis.numbers:
        ax.tick_params(axis=which, **({"labelbottom": False} if which == "x" else {"labelleft": False, "labelright": False}))


def _second(ax, which: str, axis) -> None:
    """A second scale on the opposite side, worked out from the first by a formula."""
    if not axis.second.strip() or ax.name != "rectilinear":
        return
    lo, hi = sorted(getattr(ax, f"get_{which}lim")())
    grid = np.geomspace(lo, hi, 2001) if axis.scale == "log" and lo > 0 else np.linspace(lo, hi, 2001)
    sec = ax.secondary_xaxis("top") if which == "x" else ax.secondary_yaxis("right")
    ruler = getattr(sec, f"{which}axis")
    ruler.set_minor_locator(NullLocator())
    ax.tick_params(which="both", **({"top": False} if which == "x" else {"right": False}))
    label = getattr(sec, f"set_{which}label")
    try:
        v = np.broadcast_to(np.asarray(evaluate(axis.second, {"x": grid, "y": grid}), float), grid.shape)
        ok = np.isfinite(v)
        g, v = grid[ok], v[ok]
        step = np.diff(v)
        if len(v) < 2 or not (np.all(step > 0) or np.all(step < 0)):
            raise ValueError
    except (FormulaError, ValueError, TypeError):
        ruler.set_major_locator(NullLocator())
        label("The second scale needs a formula that only rises or only falls", color="#C62828", fontsize="small")
        return
    a, b = min(v[0], v[-1]), max(v[0], v[-1])
    if a > 0 and b / a > 50:
        t = 10.0 ** np.arange(np.ceil(np.log10(a)), np.floor(np.log10(b)) + 1)
    else:
        t = MaxNLocator(7, steps=[1, 2, 2.5, 5, 10]).tick_values(a, b)
    t = t[(t >= a) & (t <= b)]
    order = np.argsort(v)
    ruler.set_major_locator(FixedLocator(np.interp(t, v[order], g[order])))
    ruler.set_major_formatter(FixedFormatter([f"{q:.6g}".replace("-", "\u2212") for q in t]))
    label(safe_text(axis.second_label))


def plots_for(sheet, cols, kind) -> list[Plot]:
    """Plots of one type for the chosen columns, or for the whole sheet if none of them fits."""
    if kind in XYZ:
        zs = [c for c in cols if c.role == "Z"] or [c for c in sheet.columns if c.role == "Z"]
        out = []
        for z in zs:
            x, y = sheet.x_for(z), sheet.x_for(z, "Y")
            if x and y:
                out.append((x, y, z))
        three = [c for c in cols if not c.is_text]
        three = three if len(three) == 3 else [c for c in sheet.columns if not c.is_text and len(c.values)]
        if not out and len(three) == 3:
            out = [tuple(three)]
        if not out:
            raise ValueError(f"{KINDS[kind]} needs X, Y and Z columns. Select three columns, or right-click a column and choose Set as > Z. "
                             "If your data is a matrix, first choose Worksheet > Stack Columns.")
        return [Plot(kind, sheet.id, x.id, y.id, z.id, alpha=0.6 if kind == "bubble" else 1.0) for x, y, z in out]
    ys = [c for c in cols if c.role == "Y"] or [c for c in sheet.columns if c.role == "Y"]
    if kind in STAT:
        ys = [c for c in ys if not c.is_text] or [c for c in sheet.columns if c.role == "Y" and not c.is_text]
    if not ys:
        raise ValueError("This sheet has no Y column. Right-click a column and choose Set as > Y.")
    out = []
    for y in ys:
        x = sheet.x_for(y)
        if kind in STAT:
            by = [*(c.id for c in groupings(sheet, cols, x)), None, None]
            out.append(Plot(kind, sheet.id, x.id if x else None, y.id, group_id=by[0], split_id=by[1], show_points=kind == "meanbar"))
            continue
        out.append(Plot(kind, sheet.id, x.id if x else None, y.id, **(sheet.errors_for(y, x) if kind in ERRORS else {})))
    return out


def groupings(sheet, cols, x=None) -> list:
    """Columns whose texts repeat, so that they divide the values into groups: those selected, otherwise the first one."""
    def repeats(c):
        seen = [t for t in c.values.tolist() if t] if c.is_text else []
        return 0 < len(set(seen)) < len(seen)
    return [c for c in cols if repeats(c)][:2] or [c for c in ([x] if x is not None and x.is_text else sheet.columns) if repeats(c)][:1]


def _names(column, n) -> np.ndarray | None:
    return None if column is None else np.array([column.text(i) if i < len(column.values) else "" for i in range(n)])


def _draw_stat(ax, layer: Layer, stat, first_color: int) -> tuple[list, list]:
    """Boxes, violins, means and points. Returns (names under the axis, entries of the legend)."""
    cats, spots = [], []                 # names; (category, colour series, values, plot)
    by_group = any(g is not None for *_, g, _ in stat)
    series: dict = {}                    # (plot, part) -> (legend text, color)
    for p, v, label, color, group, part in stat:
        group = group if group is not None else np.full(len(v), label)
        ok = np.isfinite(v) & (group != "") & (part != "" if part is not None else True)
        v, group, part = v[ok], group[ok], part[ok] if part is not None else None
        home = object() if not by_group else None       # without groups each curve has its own place, even if names repeat
        for sub in [None] if part is None else dict.fromkeys(part.tolist()):
            key = (p.id, sub)
            many = sum(q.id != p.id for q, *_ in stat) > 0
            series[key] = (label if sub is None else f"{label}, {sub}" if many else sub,
                           color if sub is None else PALETTE[(first_color + len(series)) % len(PALETTE)], p)
            for name in dict.fromkeys(group.tolist()):
                spot = (home, name)
                if spot not in cats:
                    cats.append(spot)
                w = v[(group == name) & (part == sub if sub is not None else True)]
                if len(w):
                    spots.append((cats.index(spot), key, w))
    side = list(series) if by_group or any(k[1] is not None for k in series) else []    # drawn next to each other
    if not by_group and side:            # each curve is a place, its parts are side by side
        side = list(dict.fromkeys(k[1] for k in series))
    row = lambda key: 0 if len(side) < 2 else side.index(key if by_group else key[1])
    m = max(1, len(side))
    places = []
    for c, key, v in spots:
        _, color, p = series[key]
        pos, wide = c + 1 + (row(key) - (m - 1) / 2) * 0.8 / m, 1 / m if m == 1 else 0.9 / m
        top = float(v.max())
        if p.kind == "box":
            b = ax.boxplot([v], positions=[pos], widths=0.5 * wide * (1 if m == 1 else 1.4), patch_artist=True, manage_ticks=False,
                           showfliers=not p.show_points)
            b["boxes"][0].set(facecolor=color, alpha=0.5 * p.alpha)
            b["medians"][0].set(color="black")
        elif p.kind == "violin" and len(v) > 1 and np.ptp(v) > 0:
            b = ax.violinplot([v], positions=[pos], showmedians=True, widths=0.7 * wide)
            for k, a in b.items():
                for body in a if k == "bodies" else [a]:
                    body.set(color=color, alpha=0.5 * p.alpha) if k == "bodies" else body.set(color=color)
            top = float(v.max() + 0.1 * np.ptp(v))
        elif p.kind == "meanbar":
            sd = v.std(ddof=1) if len(v) > 1 else np.nan
            e = {"sd": sd, "sem": sd / np.sqrt(len(v)), "ci": sd / np.sqrt(len(v)) * tdist.ppf(0.975, max(1, len(v) - 1))}.get(p.spread)
            ax.bar(pos, v.mean(), 0.7 * wide, color=color, alpha=0.55 * p.alpha, edgecolor=color)
            if e is not None and np.isfinite(e):
                ax.errorbar(pos, v.mean(), e, color="black", capsize=4, lw=1.2, fmt="none", zorder=4)
                top = max(top if p.show_points else 0.0, float(v.mean() + e))
        if p.kind == "strip" or p.show_points:
            jitter = np.random.default_rng(len(places)).uniform(-0.16, 0.16, len(v)) * wide
            ax.plot(pos + jitter, v, ls="none", marker=p.marker, ms=p.marker_size * 0.8, color=color, mec="white", mew=0.4, zorder=3,
                    alpha=0.8 * p.alpha)
        if p.kind == "strip":
            ax.plot([pos - 0.22 * wide, pos + 0.22 * wide], [v.mean()] * 2, color="black", lw=1.8, zorder=4)
        places.append((c, pos, v, top))
    if layer.signif:
        _brackets(ax, layer, places, m)
    key = [(Patch(facecolor=c, alpha=0.6 * p.alpha), safe_text(t), p.id) for t, c, p in series.values() if p.in_legend]
    if not by_group and side:
        key = list({t.rsplit(", ", 1)[-1]: (h, t.rsplit(", ", 1)[-1], i) for h, t, i in reversed(key)}.values())[::-1]
    return [name for _, name in cats], key if len(side) > 1 else []


def _brackets(ax, layer: Layer, places, m) -> None:
    """Mark groups that differ significantly. P values are corrected for the number of comparisons (Holm)."""
    todo = [(a, b) for i, a in enumerate(places) for b in places[i + 1:] if (m == 1 or a[0] == b[0]) and len(a[2]) > 1 and len(b[2]) > 1]
    if not todo or len(todo) > 60:
        return
    found = []
    for a, b in todo:
        with np.errstate(all="ignore"):
            p = (ttest_ind(a[2], b[2], equal_var=False) if layer.signif == "welch" else mannwhitneyu(a[2], b[2], alternative="two-sided")).pvalue
        found.append((p if np.isfinite(p) else 1.0, a, b))
    found.sort(key=lambda f: f[0])
    log = layer.y.scale == "log"
    if log and min(float(v.min()) for *_, v, _ in places) <= 0:
        return
    go, back = (np.log10, lambda u: 10**u) if log else (lambda u: u, lambda u: u)
    low = min(float(go(v.min())) for *_, v, _ in places)
    if not log and any(p.kind == "meanbar" for p in layer.plots):
        low = min(low, 0.0)
    high = max(float(go(t)) for *_, t in places)
    step = 0.075 * ((high - low) or 1.0)
    level, worst, marks = {x: float(go(t)) for _, x, _, t in places}, 0.0, []
    for i, (p, a, b) in enumerate(found):
        worst = max(worst, min(1.0, p * (len(found) - i)))
        if worst < 0.05:
            marks.append((worst, *sorted((a[1], b[1]))))
    for p, x1, x2 in sorted(marks, key=lambda q: q[2] - q[1]):
        under = [x for x in level if x1 <= x <= x2]
        y = max(level[x] for x in under) + step
        for x in under:
            level[x] = y + 0.35 * step
        ax.plot([x1, x1, x2, x2], [back(y - 0.25 * step), back(y), back(y), back(y - 0.25 * step)], color="black", lw=1, zorder=5)
        ax.text((x1 + x2) / 2, back(y - 0.1 * step), "***" if p < 0.001 else "**" if p < 0.01 else "*", ha="center", va="bottom", zorder=5)
        ax.plot([x1], [back(y + step)], alpha=0)      # room for the stars


def family(kind: str) -> str:
    """The kind of axes a plot type needs, by matplotlib's name."""
    return "polar" if kind in POLAR else "3d" if kind in THREE else "rectilinear"


def projection(layer: Layer) -> str:
    return family(layer.plots[0].kind) if layer.plots else "rectilinear"


def to_grid(x, y, z, size=150):
    """(x values, y values, matrix) from scattered XYZ data: as it is if it lies on a grid, otherwise interpolated."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[ok], y[ok], z[ok]
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        raise ValueError("at least three points that are not in a line are needed")
    # Values that differ only by rounding belong to the same grid line.
    (ux, i), (uy, j) = (np.unique(np.round((v - v.min()) / np.ptp(v), 9), return_inverse=True) for v in (x, y))
    if len(ux) * len(uy) <= 2 * len(x):
        total, count = np.zeros((len(uy), len(ux))), np.zeros((len(uy), len(ux)))
        np.add.at(total, (j, i), z)
        np.add.at(count, (j, i), 1)
        with np.errstate(invalid="ignore"):
            return x.min() + ux * np.ptp(x), y.min() + uy * np.ptp(y), total / count
    gx, gy = np.linspace(x.min(), x.max(), size), np.linspace(y.min(), y.max(), size)
    X, Y = np.meshgrid(np.linspace(0, 1, size), np.linspace(0, 1, size))
    try:
        return gx, gy, griddata(np.column_stack([(x - x.min()) / np.ptp(x), (y - y.min()) / np.ptp(y)]), z, (X, Y))
    except Exception as exc:  # Qhull has its own error class
        raise ValueError("the points cannot be interpolated; are they all in a line?") from exc


def _norm(layer: Layer, z):
    v = z[np.isfinite(z)]
    if layer.z.scale == "log":
        v = v[v > 0]
    if not len(v):
        raise ValueError("there are no values to show")
    lo = layer.z.min if layer.z.min is not None else float(v.min())
    hi = layer.z.max if layer.z.max is not None else float(v.max())
    if layer.z.scale == "log" and lo <= 0:
        lo = float(v.min())
    if hi <= lo:
        hi = lo + (abs(lo) or 1)
    return (mcolors.LogNorm if layer.z.scale == "log" else mcolors.Normalize)(lo, hi)


def _bar(fig, ax, art, label):
    """Colour scale beside a layer."""
    if fig.parts["placed"]:
        if ax.name == "3d":
            b = ax.get_position()
            where = dict(cax=fig.add_axes([b.x1 + 0.02, b.y0 + 0.1 * b.height, 0.035 * b.width, 0.8 * b.height]))
        else:
            where = dict(cax=ax.inset_axes([1.03, 0, 0.045, 1]))
    else:
        where = dict(ax=ax, **(dict(shrink=0.7, pad=0.1) if ax.name == "3d" else {}))
    fig.colorbar(art, **where, label=label)


def _draw_xyz(ax, p: Plot, layer: Layer, x, y, z, color, label, line, fig, zlabel):
    """Plot types with a third column. Returns the artist."""
    if p.kind == "scatter3d":
        return ax.scatter(x, y, z, s=p.marker_size**2, color=color, marker=p.marker, alpha=p.alpha, label=label)
    if p.kind == "line3d":
        return ax.plot(x, y, z, label=label, **line)[0]
    if p.kind == "bubble":
        a = np.abs(z)
        top = np.nanmax(a) if np.isfinite(a).any() else 0
        s = (5 * p.marker_size) ** 2 * np.nan_to_num(a / top if top else a)
        return ax.scatter(x, y, s=s, color=color, alpha=p.alpha, edgecolors="white", linewidths=0.6, label=label, zorder=line["zorder"])
    norm = _norm(layer, z)
    paint = dict(cmap=p.cmap, norm=norm, alpha=p.alpha)
    if p.kind == "colormap":
        h = ax.scatter(x, y, c=z, s=p.marker_size**2, marker=p.marker, zorder=line["zorder"], **paint)
    elif p.kind == "contour":
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        ok &= z > 0 if layer.z.scale == "log" else True
        space = np.geomspace if layer.z.scale == "log" else np.linspace
        h = ax.tricontourf(x[ok], y[ok], z[ok], space(norm.vmin, norm.vmax, 21), extend="both" if layer.z.min is not None or layer.z.max is not None
                           else "neither", **paint)
    else:
        gx, gy, m = to_grid(x, y, z)
        if p.kind == "heatmap":
            h = ax.pcolormesh(gx, gy, m, shading="nearest", rasterized=True, **paint)
        else:
            k = dict(rcount=100, ccount=100)
            h = ax.plot_surface(*np.meshgrid(gx, gy), m, linewidth=0, antialiased=True, **k, **paint)
    _bar(fig, ax, h, safe_text(layer.z.label or p.label or zlabel))
    return h


def _draw_layer(ax, layer: Layer, project: Project, fig, first_color: int, right=False):
    flat, zlab = ax.name == "rectilinear", ""
    stat, xlab, ylab = [], "", ""
    cats: list[str] = []
    bars = [p for p in layer.plots if p.kind == "column" and p.visible]
    handles = []
    for k, p in enumerate(layer.plots):
        r = _resolve(p, project) if p.visible else None
        if r is None:
            continue
        x, y, errs, z, xcol, ycol = r
        if family(p.kind) != ax.name or (p.kind in XYZ and z is None):
            continue
        out = ycol.hidden_array(len(y))
        if out.any():  # for reading points, rows keep their numbers
            y = np.where(out, np.nan, y)
        if not np.any(np.isfinite(y)):
            continue
        color = p.color or PALETTE[(first_color + k) % len(PALETTE)]
        label = safe_text(plot_label(p, project))
        line = dict(color=color, lw=p.line_width, ls=p.line_style, alpha=p.alpha, zorder=2 + k * 0.2)  # errorbar() adds 0.1 to its points
        if x.dtype.kind == "U":
            for t in x:
                if t not in cats:
                    cats.append(str(t))
            x = np.array([cats.index(t) for t in x], dtype=float)
        if p.kind in POINTS:
            fig.parts["points"][p.id] = (ax, x, y)
        sheet = project.sheet(p.sheet_id)
        gcol = sheet.column(p.group_id) if p.kind in STAT and p.group_id else None
        scol = sheet.column(p.split_id) if p.kind in STAT and p.split_id else None
        gnames, snames = _names(gcol, len(y)), _names(scol, len(y))
        bad = ycol.mask_array(len(y))
        if xcol is not None:
            bad |= xcol.mask_array(len(y))
        if bad.any():
            if p.kind in POINTS and fig.parts["show_masked"]:
                ax.plot(x[bad], y[bad], ls="none", marker="x", color="#A0A0A0", ms=p.marker_size + 1, zorder=1.9)
        if (bad | out).any():
            keep = ~(bad | out)
            x, y, z, gnames, snames = (None if a is None else a[keep] for a in (x, y, z, gnames, snames))
            errs = {n: e[keep] for n, e in errs.items()}
            if not np.any(np.isfinite(y)):
                continue
        h = None
        if p.kind in ("line", "scatter", "line+symbol"):
            if p.kind == "scatter":
                line["ls"] = "none"
            mk = {} if p.kind == "line" else dict(marker=p.marker, ms=p.marker_size)
            if errs:
                h = ax.errorbar(x, y, yerr=_error(errs, "yerr"), xerr=_error(errs, "xerr"), capsize=3, elinewidth=1, label=label, **line, **mk)
            else:
                h = ax.plot(x, y, label=label, **line, **mk)[0]
        elif p.kind == "step":
            h = ax.step(x, y, where="mid", label=label, **line)[0]
        elif p.kind == "area":
            h = ax.fill_between(x, y, color=color, alpha=0.35 * p.alpha, lw=0, label=label)
            ax.plot(x, y, **line)
        elif p.kind == "band" and z is not None:
            h = ax.fill_between(x, y, z, color=color, alpha=0.2 * p.alpha, lw=0, label=label)
        elif p.kind == "column":
            fin = np.unique(x[np.isfinite(x)])
            step = np.min(np.diff(fin)) if len(fin) > 1 else 1.0
            w = 0.8 * step / len(bars)
            off = (bars.index(p) - (len(bars) - 1) / 2) * w
            h = ax.bar(x + off, y, w, color=color, alpha=p.alpha, label=label,
                       yerr=_error(errs, "yerr"), capsize=3)
        elif p.kind == "histogram":
            v = y[np.isfinite(y)]
            edges = np.histogram_bin_edges(v, p.bins or "sturges")
            h = ax.hist(v, edges, color=color, alpha=0.75 * p.alpha, edgecolor="white", lw=0.6, label=label)[2]
        elif p.kind in STAT:
            stat.append((p, y, label, color, gnames, snames))
        elif p.kind in POLAR:
            if p.kind == "polarscatter":
                line["ls"] = "none"
            mk = dict(marker=p.marker, ms=p.marker_size) if p.kind == "polarscatter" else {}
            h = ax.plot(np.radians(x) if layer.degrees else x, y, label=label, **line, **mk)[0]
        elif p.kind in XYZ:
            zcol = project.sheet(p.sheet_id).column(p.z_id)
            zlab = zlab or zcol.axis_label
            try:
                h = _draw_xyz(ax, p, layer, x, y, z, color, label, line, fig, zcol.axis_label)
            except (ValueError, RuntimeError) as exc:
                (ax.text2D if ax.name == "3d" else ax.text)(0.5, 0.5, f"Cannot draw: {exc}", transform=ax.transAxes, ha="center", wrap=True)
        if h is not None:  # lets the app find which curve was clicked
            for art in h if isinstance(h, (tuple, list)) else [h]:
                for a in (art if isinstance(art, (tuple, list)) else [art]):
                    if hasattr(a, "set_gid"):
                        a.set_gid(p.id)
        if h is not None and p.in_legend and p.kind not in ("contour", "heatmap", "colormap", "surface"):
            handles.append((h, label, p.id))
        if not xlab:
            xlab = ycol.axis_label if p.kind == "histogram" else ((gcol.axis_label if gcol else "") if p.kind in STAT else xcol.axis_label if xcol else "Row")
        if not ylab:
            ylab = "Count" if p.kind == "histogram" else ycol.axis_label
    if stat:
        names, key = _draw_stat(ax, layer, stat, first_color)
        handles += key
        ax.set_xticks(range(1, len(names) + 1), [safe_text(n) for n in names], rotation=0 if len(names) < 8 else 45)
        ax.set_xlim(0.4, len(names) + 0.6)
        if len({p.y_id for p, *_ in stat}) > 1:
            ylab = ""
    elif cats:
        ax.set_xticks(range(len(cats)), cats, rotation=0 if len(cats) < 8 else 45)
    if ax.name == "polar":
        ax.set_theta_zero_location("N" if layer.north else "E")
        ax.set_theta_direction(-1 if layer.x.reverse else 1)
        ax.grid(True, alpha=0.4, lw=0.7)
    ax.ord_dates = {w: axis_date(layer, project, w) for w in "xy"} if flat else {}
    for axis, which, auto in ((layer.x, "x", xlab), (layer.y, "y", ylab), (layer.z, "z", zlab))[:3 if ax.name == "3d" else 2]:
        if ax.name == "polar":
            if which == "y" and (axis.min is not None or axis.max is not None) and axis.min != axis.max:
                ax.set_ylim(axis.min, axis.max)
            continue
        if not flat:
            pass
        elif axis.scale == "log":
            getattr(ax, f"set_{which}scale")("log")
        elif right and which == "x":
            pass  # the panel's main layer sets these
        elif not (which == "x" and (stat or cats)):
            getattr(ax, f"{which}axis").set_minor_locator(AutoMinorLocator())
        getattr(ax, f"set_{which}label")(safe_text(axis.label or auto) if axis.show_label else "")
        if axis.label_pos and flat:
            getattr(ax, f"{which}axis").set_label_coords(*axis.label_pos)
        lo, hi = axis.min, axis.max
        if axis.scale == "log":
            lo, hi = (v if v is not None and v > 0 else None for v in (lo, hi))
        if lo is not None or hi is not None:
            if lo is None or hi is None or lo != hi:
                getattr(ax, f"set_{which}lim")(lo, hi)
        if axis.reverse:
            getattr(ax, f"{which}axis").set_inverted(True)
        if axis.step and axis.step > 0 and axis.scale == "linear" and not (which == "x" and (stat or cats)):
            a, b = getattr(ax, f"get_{which}lim")()
            if abs(b - a) / axis.step <= 200:  # a tiny step would draw thousands of labels
                getattr(ax, f"{which}axis").set_major_locator(MultipleLocator(axis.step))
        if flat and not (right and which == "x"):
            _ticks(ax, which, axis, ax.ord_dates[which], not (which == "x" and (stat or cats)))
        if axis.grid and flat:
            ax.grid(True, axis=which, alpha=0.3, lw=0.7)
    if layer.title:
        at = dict(zip("xy", layer.title_pos)) if layer.title_pos else {}
        ax.set_title(safe_text(layer.title), **at)
    return handles


def _break(ax, top, which: str, axis):
    """Cut a range out of an axis: squeeze it into a narrow gap, hide the gap and mark both edges. Everything on the axis
    goes through matplotlib's own scale, so curves, shapes and the mouse all follow."""
    a, b = axis.break_from, axis.break_to
    if a is None or b is None or ax.name != "rectilinear" or ax.ord_dates.get(which):
        return
    a, b = min(a, b), max(a, b)
    lim = getattr(ax, f"get_{which}lim")()
    lo, hi = sorted(lim)
    log = axis.scale == "log"
    if not lo < a < b < hi or (log and lo <= 0):
        return
    t, back = (np.log10, lambda v: 10.0**v) if log else (lambda v: np.asarray(v, float), lambda v: v)
    A, B, L, H = (float(t(v)) for v in (a, b, lo, hi))
    gap = 0.035 * (H - L - (B - A))

    def there(v):
        with np.errstate(all="ignore"):
            v = t(np.asarray(v, float))
            return np.where(v <= A, v, np.where(v >= B, v - (B - A) + gap, A + (v - A) * gap / (B - A)))

    def home(v):
        v = np.asarray(v, float)
        with np.errstate(all="ignore"):
            return back(np.where(v <= A, v, np.where(v >= A + gap, v + (B - A) - gap, A + (v - A) * (B - A) / gap)))
    getattr(ax, f"set_{which}scale")("function", functions=(there, home))
    getattr(ax, f"set_{which}lim")(*lim)
    parts = [(lo, a), (b, hi)]
    total = H - L - (B - A)
    ticks = []
    for p, q in parts:
        share = (float(t(q)) - float(t(p))) / total
        if log:
            new = 10.0 ** np.arange(np.ceil(np.log10(p) - 1e-9), np.floor(np.log10(q) + 1e-9) + 1)
        elif axis.step and axis.step > 0 and (q - p) / axis.step <= 200:
            new = np.arange(np.ceil(p / axis.step - 1e-9), np.floor(q / axis.step + 1e-9) + 1) * axis.step
        else:
            new = MaxNLocator(max(1, round(7 * share)), steps=[1, 2, 2.5, 5, 10]).tick_values(p, q)
        ticks += [v for v in new if p <= v <= q]
    ruler = getattr(ax, f"{which}axis")
    ruler.set_major_locator(FixedLocator(ticks))
    ruler.set_minor_locator(NullLocator())
    ruler.set_major_formatter(LogFormatterSciNotation() if log else ScalarFormatter())
    _format(ruler, axis)
    # In the topmost axes of the panel, over the curves and the frame but under the legend.
    mix = top.get_xaxis_transform() if which == "x" else top.get_yaxis_transform()
    s, e = -0.012, 1.012
    box = (a, s, b - a, e - s) if which == "x" else (s, a, e - s, b - a)
    top.add_patch(Rectangle(box[:2], *box[2:], transform=mix, fc=top.get_facecolor() if ax is top else "white", ec="none", clip_on=False, zorder=30))
    tick = dict(marker=[(-0.5, -1), (0.5, 1)] if which == "x" else [(-1, -0.5), (1, 0.5)], ms=11, ls="none", color="black", mew=1, clip_on=False,
                transform=mix, zorder=31)
    for v in (a, b):
        for edge in (0, 1):
            top.add_line(Line2D([v], [edge], **tick) if which == "x" else Line2D([edge], [v], **tick))


def shape_points(o: Shape) -> list:
    """The two ends of a shape, in its own coordinates."""
    if o.kind == "hline":
        return [(0.0, o.y), (1.0, o.y)]
    if o.kind == "vline":
        return [(o.x, 0.0), (o.x, 1.0)]
    return [(o.x, o.y), (o.x2, o.y2)]


def shape_transform(o: Shape, graph: Graph, axes: list, fig):
    if o.attach == "page":
        return fig.transFigure
    k = next((i for i, la in enumerate(graph.layers) if la.id == o.layer_id), 0)
    if o.kind in ("hline", "vline"):
        return axes[k].get_yaxis_transform() if o.kind == "hline" else axes[k].get_xaxis_transform()
    return axes[k].transData if o.attach == "data" else axes[k].transAxes


def _draw_shape(o: Shape, t, fig):
    z = dict(transform=t, zorder=50)
    if o.kind == "text":
        art = fig.text(o.x, o.y, safe_text(o.text), color=o.color, fontsize=o.size, rotation=o.rotation, ha="left", va="top",
                       weight="bold" if o.bold else "normal", style="italic" if o.italic else "normal", **z)
    else:
        line = dict(lw=o.stroke, ls=o.line_style if o.line_style != "none" else "-", ec=o.color)
        if o.kind in ("arrow", "line", "hline", "vline"):
            art = FancyArrowPatch(*shape_points(o), arrowstyle="-|>" if o.kind == "arrow" else "-", shrinkA=0, shrinkB=0,
                                  mutation_scale=8 + 4 * o.stroke, fc=o.color, **line, **z)
        else:
            w, h = o.x2 - o.x, o.y2 - o.y
            line["fc"] = o.fill if o.filled else "none"
            art = (Rectangle((o.x, o.y), w, h, **line, **z) if o.kind == "rect"
                   else Ellipse((o.x + w / 2, o.y + h / 2), w, h, **line, **z))
        fig.add_artist(art)
    art.set_in_layout(False)
    return art


def render(graph: Graph, project: Project, fig) -> list:
    """Draw and return one Axes per layer. fig.parts holds the legends and shapes, for the editor."""
    fig.clear()
    boxes = graph.boxes()
    # Once layers have been placed by hand, the automatic layout must not move them.
    placed = all(la.rect for b in boxes for la in b)
    fig.parts = {"legends": {}, "shapes": {}, "points": {}, "show_masked": graph.show_masked, "placed": placed}
    n = len(boxes)
    cols = max(1, min(graph.columns, n)) if graph.layout == "panels" else 1
    rows = -(-n // cols)
    link_x, link_y = n > 1 and graph.share_x, n > 1 and graph.share_y
    fig.set_layout_engine("none" if placed else "constrained")
    if not placed:
        fig.get_layout_engine().set(w_pad=0.12, h_pad=0.12)
        if link_x and rows > 1:
            fig.get_layout_engine().set(hspace=0, h_pad=0.02)
        if link_y and cols > 1:
            fig.get_layout_engine().set(wspace=0, w_pad=0.02)
    with mpl.rc_context({"font.size": graph.font_size, "xtick.direction": "in", "ytick.direction": "in",
                         "axes.linewidth": 1.0}):
        grid = fig.add_gridspec(rows, cols)
        at: dict = {}
        tops = []
        for i, box in enumerate(boxes):
            r, c = divmod(i, cols)
            ax = fig.add_subplot(grid[r, c], projection=projection(box[0]))
            flat = ax.name == "rectilinear"
            if ax.name == "3d":
                ax.disable_mouse_rotation()  # the app rotates it, so that it is saved
                ax.view_init(box[0].elev, box[0].azim)
            before = [(*divmod(j, cols), at[boxes[j][0].id]) for j in range(i)]
            same_col = [a for _, k, a in before if k == c and a.name == "rectilinear"]
            same_row = [a for k, _, a in before if k == r and a.name == "rectilinear"]
            if link_x and flat and same_col:
                ax.sharex(same_col[0])
            if link_y and flat and same_row:
                ax.sharey(same_row[0])
            at[box[0].id] = top = ax
            for la in box[1:]:
                at[la.id] = top = ax.twinx() if flat else fig.add_subplot(grid[r, c], frame_on=False)
            tops.append(top)
            if placed:
                for la in box:
                    at[la.id].set_position(la.rect)
        for la in graph.layers:
            if la.inset:
                at[la.id] = fig.add_axes(la.rect, zorder=3, projection=projection(la))
                if at[la.id].name == "3d":
                    at[la.id].disable_mouse_rotation()
                    at[la.id].view_init(la.elev, la.azim)
        axes = [at[la.id] for la in graph.layers]
        used, found = 0, {}
        double = {la.id: k for b in boxes if len(b) > 1 for k, la in enumerate(b)}
        for ax, layer in zip(axes, graph.layers):
            found[layer.id] = _draw_layer(ax, layer, project, fig, used, bool(double.get(layer.id)))
            used += len(layer.plots)
            if ax.name == "rectilinear":
                if layer.id not in double:
                    ax.tick_params(which="both", top=layer.x.opposite, right=layer.y.opposite)
                    ax.spines["right"].set_visible(layer.y.opposite)
                elif double[layer.id] == 0:
                    ax.tick_params(which="both", top=layer.x.opposite)
                ax.spines["top"].set_visible(graph.mates(layer)[0].x.opposite)
        for i, box in enumerate(boxes):
            ax = at[box[0].id]
            for la in box[1:]:
                at[la.id].set_xlabel("")
            if ax.name == "rectilinear":
                below = any(at[boxes[j][0].id].name == "rectilinear" for j in range(i + cols, n, cols))
                if link_x and below:
                    ax.set_xlabel("")
                    ax.tick_params(labelbottom=False)
                if link_y and i % cols:
                    ax.set_ylabel("")
                    ax.tick_params(labelleft=False)
            if not ax.ord_dates.get("x") and not any(b is not None for b in (box[0].x.break_from, box[0].x.break_to)):
                _second(ax, "x", box[0].x)
            if len(box) == 1 and not ax.ord_dates.get("y") and not any(b is not None for b in (box[0].y.break_from, box[0].y.break_to)):
                _second(ax, "y", box[0].y)
            # Panels that share an axis share its break.
            cut = lambda x: x.break_from is not None and x.break_to is not None
            kin = [b[0].x for j, b in enumerate(boxes) if j == i or (link_x and j % cols == i % cols)]
            _break(ax, tops[i], "x", next(filter(cut, kin), box[0].x))
            kin = [b[0].y for j, b in enumerate(boxes) if j == i or (link_y and j // cols == i // cols)]
            _break(ax, tops[i], "y", next(filter(cut, kin), box[0].y))
            for la in box[1:]:
                _break(at[la.id], tops[i], "y", la.y)
            if graph.letters and n > 1:
                spot = (dict(x=0.02, y=0.96, va="top", bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5)) if link_x and rows > 1
                        else dict(x=0 if ax.name == "rectilinear" else -0.1, y=1.02, va="bottom"))
                draw = tops[i].text2D if ax.name == "3d" else tops[i].text
                draw(s=f"({chr(97 + i % 26)})", transform=ax.transAxes, weight="bold", ha="left", zorder=41, **spot)
        for ax, layer in zip(axes, graph.layers):
            if layer.inset:
                _break(ax, ax, "x", layer.x)
                _break(ax, ax, "y", layer.y)
        held = [(top, box[0], [h for la in box for h in found[la.id]]) for top, box in zip(tops, boxes)]  # drawn over both layers' curves
        held += [(at[la.id], la, found[la.id]) for la in graph.layers if la.inset]
        for ax, layer, hs in held:
            if layer.legend and hs:
                where = (dict(loc="upper left", bbox_to_anchor=layer.legend_pos, borderaxespad=0) if layer.legend_pos
                         else dict(loc=layer.legend_loc))
                leg = ax.legend([h[0] for h in hs], [h[1] for h in hs], fontsize=layer.legend_size or "small", ncols=max(1, layer.legend_columns),
                                frameon=layer.legend_frame, fancybox=False, edgecolor="black", **where)
                if layer.legend_pos:
                    leg.set_in_layout(False)
                leg.set_zorder(40)
                fig.parts["legends"][layer.id] = (leg, [h[2] for h in hs])
        for o in graph.objects:
            t = shape_transform(o, graph, axes, fig)
            if o.visible:
                art = _draw_shape(o, t, fig)
                fig.parts["shapes"][o.id] = art
                if o.attach == "data":  # tied to the axis values: gone when they are out of view
                    ax = next((a for a, la in zip(axes, graph.layers) if la.id == o.layer_id), axes[0])
                    ax.get_xlim(), ax.get_ylim()  # brings the automatic limits up to date
                    pts = ax.transAxes.inverted().transform(t.transform(shape_points(o)[:1] if o.kind == "text" else shape_points(o)))
                    lo, hi = pts.min(axis=0), pts.max(axis=0)
                    art.set_visible(bool(np.isfinite(pts).all() and (hi >= -1e-6).all() and (lo <= 1 + 1e-6).all()))
                    if o.kind in ("hline", "vline") and o.text and art.get_visible():
                        at = dict(x=0.99, y=o.y, ha="right", va="bottom") if o.kind == "hline" else dict(x=o.x, y=0.98, ha="right", va="top", rotation=90)
                        fig.text(s=safe_text(o.text), color=o.color, fontsize=o.size, transform=t, zorder=50, **at).set_in_layout(False)
    return axes


def export(graph: Graph, project: Project, path, dpi=300) -> None:
    fig = Figure(figsize=(graph.width, graph.height), facecolor="white")
    FigureCanvasAgg(fig)
    render(graph, project, fig)
    fig.savefig(path, dpi=dpi)
