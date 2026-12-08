"""Peak Analyzer: baseline, peak finding, and fitting or integrating the peaks."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import interpolate, signal

from . import analysis
from . import fitting as ft

BASELINES = {"none": "None", "ends": "Straight line between the ends", "als": "Automatic (smooth curve)", "anchors": "Points you place",
             "fit_constant": "Constant, fitted with the peaks", "fit_line": "Straight line, fitted with the peaks"}
INTEGRATE = "Integrate only"
SHAPES = {"Gaussian": (ft.gauss, ["xc", "w", "H"]), "Lorentzian": (ft.lorentz, ["xc", "w", "H"]),
          "Pseudo-Voigt": (ft.pvoigt, ["xc", "w", "H", "mu"]), "Voigt": (ft.voigt, ["xc", "wG", "wL", "H"])}
COLUMNS = ["Center", "Center error", "FWHM", "FWHM error", "Height", "Height error", "Area", "Area error", "Area %", "Equivalent width"]
DEFAULT = {"lo": None, "hi": None, "base": {"method": "ends", "smoothness": 5.0, "asymmetry": 0.01, "anchors": [], "curve": "Straight lines"},
           "direction": "up", "smooth": 1, "prominence": 10.0, "hidden": False, "limit": 10, "refind": False, "shape": "Gaussian",
           "peaks": [], "share": False, "use_err": False, "robust": ""}


@dataclass
class Result:
    rows: list[dict]           # one per peak, keyed by COLUMNS
    x: np.ndarray
    y: np.ndarray
    base: np.ndarray           # on x
    fitted: np.ndarray         # peaks + baseline, on x (nan when only integrating)
    grid: np.ndarray           # fine x for smooth curves
    grid_base: np.ndarray
    curves: list[np.ndarray]   # each peak + baseline, on grid
    starts: list[dict]         # parameters by name, as start values for next time
    fit: ft.FitResult | None

    @property
    def total(self):
        return self.grid_base + sum((c - self.grid_base for c in self.curves), np.zeros(len(self.grid)))


def prepare(p: dict, x, y, err=None):
    n = min([len(x), len(y)] + ([len(err)] if err is not None else []))
    x, y = np.asarray(x[:n], float), np.asarray(y[:n], float)
    ok = np.isfinite(x) & np.isfinite(y)
    if p.get("lo") is not None:
        ok &= x >= p["lo"]
    if p.get("hi") is not None:
        ok &= x <= p["hi"]
    if ok.sum() < 5 or np.ptp(x[ok]) == 0:
        raise ValueError("At least 5 points are needed in the X range")
    o = np.argsort(x[ok], kind="stable")
    return x[ok][o], y[ok][o], err[:n][ok][o] if err is not None else None


# -- baseline -----------------------------------------------------------------------
def suggest_anchors(x, y, direction="up", n=8) -> list[list[float]]:
    """Points along the side of the curve that faces away from the peaks."""
    out = []
    q = 20 if direction == "up" else 80
    edges = np.linspace(x[0], x[-1], n + 1)
    for a, b in zip(edges, edges[1:]):
        m = (x >= a) & (x <= b)
        if m.any():
            out.append([float((a + b) / 2), float(np.percentile(y[m], q))])
    k = max(1, len(x) // 50)
    out[0] = [float(x[0]), float(np.median(y[:k]))]
    out[-1] = [float(x[-1]), float(np.median(y[-k:]))]
    # Drop points that sit on a peak: far from the line through their neighbours on the peak side.
    noise = np.median(np.abs(np.diff(y))) * 3 + 0.02 * np.ptp(y)
    s = 1 if direction == "up" else -1
    i = 1
    while i < len(out) - 1:
        (xa, ya), (xb, yb), (xc, yc) = out[i - 1:i + 2]
        line = ya + (yc - ya) * (xb - xa) / (xc - xa)
        if s * (yb - line) > noise:
            out.pop(i)
            i = max(1, i - 1)
        else:
            i += 1
    return out


def baseline(p: dict, x, y) -> np.ndarray:
    b = p["base"]
    m = b["method"]
    if m == "none":
        return np.zeros(len(x))
    if m == "als":
        s = 1 if p["direction"] == "up" else -1
        ux, uy = analysis.clean(x, y)
        _, _, z = analysis.baseline(ux, s * uy, b["smoothness"], b["asymmetry"])[1]
        return np.interp(x, ux, s * z)
    if m == "anchors":
        pts = sorted({float(a): float(v) for a, v in b["anchors"]}.items())
        if not pts:
            return np.zeros(len(x))
        ax, ay = np.array(pts).T
        if len(pts) > 2 and b.get("curve") == "Smooth curve":
            return interpolate.PchipInterpolator(ax, ay)(np.clip(x, ax[0], ax[-1]))
        return np.interp(x, ax, ay)
    k = max(1, len(x) // 50)
    if m == "fit_constant":
        return np.full(len(x), np.percentile(y, 10 if p["direction"] == "up" else 90))
    return np.interp(x, [x[0], x[-1]], [np.median(y[:k]), np.median(y[-k:])])


# -- finding ------------------------------------------------------------------------
def find(p: dict, x, d) -> list[dict]:
    """Peaks in baseline-corrected data, left to right, as {"xc", "w", "H"}."""
    noise = 1.4826 * float(np.median(np.abs(np.diff(d, 2)))) / np.sqrt(6)
    quiet = signal.medfilt(d, 3)
    d = np.where(np.abs(d - quiet) > 10 * noise, quiet, d)  # one stray point is not a peak
    v = d if p["direction"] == "up" else -d
    n = len(v)
    win = int(p["smooth"]) | 1
    if win >= 5 and n > win:
        v = signal.savgol_filter(v, win, 2)
    # Wiggles of the noise are not peaks, whatever the threshold.
    floor = 6 * noise / np.sqrt(max(win / 2.25, 1))
    i, pr = signal.find_peaks(v, prominence=max(np.ptp(v) * p["prominence"] / 100, floor, 1e-300))
    strength = dict(zip(i.tolist(), pr["prominences"].tolist()))
    if p["hidden"]:  # a shoulder shows up as a dip of the second derivative
        broad = signal.peak_widths(v, i)[0] if len(i) else [0]
        w2 = min(max(win, 7, int(0.35 * min(broad)) | 1), n if n % 2 else n - 1)  # as smooth as the narrowest peak allows
        if w2 >= 5:
            c = -signal.savgol_filter(v, w2, 2, deriv=2)
            rough = 6 * noise * float(np.linalg.norm(signal.savgol_coeffs(w2, 2, deriv=2)))
            j, pj = signal.find_peaks(c, prominence=max(np.max(c) * max(p["prominence"], 5) / 100, rough, 1e-300))
            for k, s in zip(j.tolist(), pj["prominences"].tolist()):
                if v[k] > np.max(v) * p["prominence"] / 200 and all(abs(k - q) > w2 // 2 for q in strength):
                    strength[k] = s / np.max(c) * np.ptp(v) * 0.5
    best = sorted(sorted(strength, key=lambda k: -strength[k])[:int(p["limit"])])
    return [start_at(p, x, d, float(x[k])) for k in best]


def start_at(p: dict, x, d, xc: float) -> dict:
    """Start values for a peak at xc, read off the data."""
    s = 1 if p["direction"] == "up" else -1
    k = int(np.argmin(np.abs(x - xc)))
    v = s * d
    h = float(np.median(v[max(0, k - 1):k + 2]))
    if h <= 0:
        h = float(np.ptp(v)) / 20 or 1.0
    a = b = k
    while a > 0 and v[a] > h / 2:
        a -= 1
    while b < len(v) - 1 and v[b] > h / 2:
        b += 1
    near = min(abs(x[k] - x[a]), abs(x[b] - x[k])) or max(abs(x[k] - x[a]), abs(x[b] - x[k]))  # the side without a neighbour
    return {"xc": float(xc), "w": float(2 * near or np.ptp(x) / 50), "H": s * h}


# -- fitting ------------------------------------------------------------------------
def voigt_fwhm(g, lo):
    return 0.5346 * lo + np.sqrt(0.2166 * lo**2 + g**2)


def _fwhm(shape, q):
    return voigt_fwhm(abs(q["wG"]), abs(q["wL"])) if shape == "Voigt" else abs(q["w"])


def _area(shape, q):
    if shape == "Voigt":
        s, g = max(abs(q["wG"]), 1e-300) / np.sqrt(2 * ft.SQ), abs(q["wL"]) / 2
        from scipy.special import voigt_profile
        return q["H"] / voigt_profile(0, s, g)
    g, lz = q["H"] * abs(q["w"]) * ft._GA, q["H"] * abs(q["w"]) * ft._LA
    return g if shape == "Gaussian" else lz if shape == "Lorentzian" else q["mu"] * lz + (1 - q["mu"]) * g


def _model(shape, n, share, base):
    """(Model, for each peak the index of each of its parameters)."""
    f, names = SHAPES[shape]
    wide = [k for k in names if k[0] in "wm"]
    params = {"fit_constant": ["y0"], "fit_line": ["y0", "slope"]}.get(base, [])
    nb = len(params)
    if share:
        params = params + wide
    where = []
    for i in range(1, n + 1):
        at = {}
        for k in names:
            if share and k in wide:
                at[k] = nb + wide.index(k)
            else:
                at[k] = len(params)
                params.append(f"{k}{i}")
        where.append(at)

    def func(x, *q):
        out = np.zeros(np.shape(x))
        if nb:
            out = out + q[0] + (q[1] * (x - x0[0]) if nb == 2 else 0)
        for at in where:
            out = out + f(x, *[q[at[k]] for k in names])
        return out
    x0 = [0.0]  # the slope turns about the middle of the data, so that it is independent of y0
    label = f"{n} x {shape}" + (", same width" if share else "")
    return ft.Model(label, f"sum of {n} {shape} peaks" + (" + baseline" if nb else ""), params, func, lambda x, y: []), where, nb, x0


def analyze(p: dict, x, y, err=None) -> Result:
    """Run the whole recipe. Its peak list holds start values, with "hold" naming those kept fixed."""
    x, y, err = prepare(p, x, y, err)
    b = baseline(p, x, y)
    peaks = [dict(q) for q in p["peaks"]]
    if p.get("refind") or not peaks:
        peaks = find(p, x, y - b)
    if not peaks:
        raise ValueError("No peaks found")
    if p["shape"] == INTEGRATE:
        return _integrate(p, x, y, b, sorted(peaks, key=lambda q: q["xc"]))
    shape, n = p["shape"], len(peaks)
    f, names = SHAPES[shape]
    m, where, nb, mid = _model(shape, n, bool(p.get("share")), p["base"]["method"])
    mid[0] = float((x[0] + x[-1]) / 2)
    span = float(np.ptp(x))
    least = max(float(np.median(np.diff(np.unique(x)))) * 1.0, span * 1e-9)
    k = len(m.params)
    p0, lo, hi, fixed = np.zeros(k), np.full(k, -np.inf), np.full(k, np.inf), np.zeros(k, bool)
    if nb:
        p0[0] = float(np.mean(b))
        if nb == 2:
            p0[1] = float((b[-1] - b[0]) / span)
    s = 1 if p["direction"] == "up" else -1
    count = np.zeros(k)
    for q, at in zip(peaks, where):
        hold = q.get("hold", [])
        fresh = start_at(p, x, y - b, q["xc"])
        q.setdefault("w", fresh["w"])
        if "H" not in hold:
            q["H"] = fresh["H"]
        q.setdefault("mu", 0.5)
        q.setdefault("wG", q["w"] * 0.6)
        q.setdefault("wL", q["w"] * 0.6)
        for name in names:
            j = at[name]
            p0[j] += q[name]
            count[j] += 1
            fixed[j] |= name in hold or (name in ("wG", "wL", "w") and "w" in hold)
            if name == "xc":
                lo[j], hi[j] = min(x[0], q["xc"]), max(x[-1], q["xc"])
            elif name == "mu":
                lo[j], hi[j] = 0, 1
            elif name == "H":
                lo[j], hi[j] = (0, np.inf) if s > 0 else (-np.inf, 0)
            else:
                lo[j], hi[j] = (least if name == "w" else 0), 2 * span
    many = count > 1
    p0[many] /= count[many]  # a shared width starts from the average
    p0 = np.where(fixed, p0, np.clip(p0, lo, hi))
    target = y if nb else y - b
    r = ft.fit(m, x, target, p0, fixed, lo, hi, err if p.get("use_err") else None, robust=p.get("robust", ""))
    vals = r.values
    grid = np.linspace(x[0], x[-1], max(1000, min(4 * len(x), 20000)))
    if nb:
        line = lambda t: vals[0] + (vals[1] * (t - mid[0]) if nb == 2 else 0 * t)
        b, gb = line(x), line(grid)
    else:
        ux, i = np.unique(x, return_index=True)
        gb = np.interp(grid, ux, b[i])
    order = sorted(range(n), key=lambda i: vals[where[i]["xc"]])
    rows, curves, starts = [], [], []

    def numbers(v, at):
        q = {name: v[at[name]] for name in names}
        return np.array([q["xc"], _fwhm(shape, q), q["H"], _area(shape, q)])
    for i in order:
        at = where[i]
        q = {name: float(vals[at[name]]) for name in names}
        v0 = numbers(vals, at)
        jac = np.zeros((4, k))
        for j in set(at.values()):
            if r.free[j]:
                h = 1e-5 * (abs(r.scale[j]) if j != at["xc"] else max(v0[1], least))
                up, dn = vals.copy(), vals.copy()
                up[j] += h
                dn[j] -= h
                jac[:, j] = (numbers(up, at) - numbers(dn, at)) / (2 * h)
        e = np.sqrt(np.abs(np.einsum("ij,jk,ik->i", jac, r.cov, jac)))
        c = f(grid, *[q[name] for name in names])
        curves.append(c + gb)
        rows.append(dict(zip(COLUMNS, [v0[0], e[0], v0[1], e[1], v0[2], e[2], v0[3], e[3], np.nan, _ew(p, grid, c, gb)])))
        starts.append(q | {"w": float(v0[1])} | ({"hold": peaks[i]["hold"]} if peaks[i].get("hold") else {}))
    _percent(rows)
    return Result(rows, x, y, b, (r.predict(x) if nb else r.predict(x) + b), grid, gb, curves, starts, r)


def _ew(p, x, c, b) -> float:
    """Equivalent width against the baseline; positive for absorption."""
    return float(-np.trapezoid(c / b, x)) if p["base"]["method"] != "none" and np.all(b > 0) else np.nan


def _percent(rows):
    total = sum(r["Area"] for r in rows)
    for r in rows:
        r["Area"], r["Area %"] = float(r["Area"]), float(100 * r["Area"] / total) if total else np.nan


def _integrate(p, x, y, b, peaks) -> Result:
    """Area of each peak down to the baseline, split from its neighbours at the lowest point between them."""
    s = 1 if p["direction"] == "up" else -1
    v = s * (y - b)
    top = [int(np.argmin(np.abs(x - q["xc"]))) for q in peaks]
    cuts = [0] + [a + int(np.argmin(v[a:c + 1])) for a, c in zip(top, top[1:])] + [len(x) - 1]
    grid = x
    rows, curves = [], []
    for q, k, a, c in zip(peaks, top, cuts, cuts[1:]):
        left = next((j for j in range(k, a, -1) if v[j] <= 0), a)
        right = next((j for j in range(k, c) if v[j] <= 0), c)
        part = slice(left, right + 1)
        area = s * float(np.trapezoid(np.maximum(v[part], 0), x[part])) if right > left else 0.0
        from .region import _width
        one = np.where((np.arange(len(x)) >= left) & (np.arange(len(x)) <= right), np.maximum(v, 0), 0)
        j = left + int(np.argmax(v[part]))
        curves.append(s * one + b)
        rows.append(dict(zip(COLUMNS, [float(x[j]), np.nan, float(_width(x, one)) if one.any() else np.nan, np.nan, float(s * v[j]), np.nan,
                                       area, np.nan, np.nan, _ew(p, x, s * one, b)])))
    _percent(rows)
    return Result(rows, x, y, b, np.full(len(x), np.nan), grid, b, curves, [dict(q) for q in peaks], None)
