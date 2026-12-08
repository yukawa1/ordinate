"""Quick measurements on the part of a curve between two X values."""
from __future__ import annotations

import numpy as np
from scipy import signal

from . import fitting as ft
from .analysis import clean

BASELINES = ["From edges", "Zero"]


def cut(x, y, lo, hi):
    """Sorted points inside the range, with interpolated points at its two ends."""
    x, y = clean(x, y)
    lo, hi = max(lo, x[0]), min(hi, x[-1])
    inside = (x > lo) & (x < hi)
    if lo >= hi or inside.sum() < 2:
        raise ValueError("Too few points in this region")
    g = np.concatenate([[lo], x[inside], [hi]])
    return g, np.interp(g, x, y)


def _width(x, d):
    """Full width at half maximum of d, or nan if it does not fall to half on both sides."""
    i = int(np.argmax(d))
    half, ends = d[i] / 2, []
    for side in (range(i, -1, -1), range(i, len(d))):
        side = list(side)
        j = next((n for n, k in enumerate(side) if d[k] <= half), None)
        if not j:
            return np.nan
        a, b = side[j - 1], side[j]
        ends.append(x[a] + (x[b] - x[a]) * (d[a] - half) / (d[a] - d[b]))
    return abs(ends[1] - ends[0])


def integrate(x, y, lo, hi, base=BASELINES[0]):
    """Returns (values by name, x, y, baseline)."""
    x, y = cut(x, y, lo, hi)
    b = np.zeros(len(x)) if base == "Zero" else np.interp(x, [x[0], x[-1]], [y[0], y[-1]])
    d = y - b
    area = float(np.trapezoid(d, x))
    up = d if area >= 0 else -d
    i = int(np.argmax(up))
    centre = float(np.trapezoid(d * x, x) / area) if area else np.nan
    if not x[0] <= centre <= x[-1]:  # meaningless when the curve crosses the baseline
        centre = np.nan
    out = {"Area": area, "Centroid": centre, "Peak X": float(x[i]),
           "Height": float(d[i]), "FWHM": float(_width(x, up))}
    if base != "Zero" and np.all(b > 0):
        out["Equivalent width"] = float(np.trapezoid(1 - y / b, x))  # positive for absorption
    return out, x, y, b


def statistics(x, y, lo, hi):
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    v = y[np.isfinite(x) & np.isfinite(y) & (x >= lo) & (x <= hi)]
    if not len(v):
        raise ValueError("No points in this region")
    sd = float(np.std(v, ddof=1)) if len(v) > 1 else np.nan
    return {"Points": len(v), "Mean": float(v.mean()), "SD": sd, "SEM": sd / np.sqrt(len(v)), "Minimum": float(v.min()),
            "Median": float(np.median(v)), "Maximum": float(v.max())}


def peaks(x, y, lo, hi, prominence=10.0):
    """One dict per peak; prominence is a percentage of the Y range in the region."""
    x, y = cut(x, y, lo, hi)
    i, pr = signal.find_peaks(y, prominence=max(np.ptp(y) * prominence / 100, 1e-300))
    if not len(i):
        raise ValueError("No peaks in this region")
    w = signal.peak_widths(y, i, 0.5)
    k = np.arange(len(x))
    return [{"Peak X": float(x[j]), "Peak Y": float(y[j]), "FWHM": float(np.interp(r, k, x) - np.interp(q, k, x)), "Prominence": float(p)}
            for j, q, r, p in zip(i, w[2], w[3], pr["prominences"])]


def fit(x, y, lo, hi, model, sigma=None):
    n = min([len(x), len(y)] + ([len(sigma)] if sigma is not None else []))
    x, y = x[:n], y[:n]
    ok = np.isfinite(x) & np.isfinite(y) & (x >= lo) & (x <= hi)
    m = ft.MODELS[model]
    if ok.sum() < len(m.params):
        raise ValueError("Too few points in this region")
    with np.errstate(all="ignore"):
        p = np.array(m.guess(x[ok], y[ok]), float)
    if len(p) != len(m.params) or not np.isfinite(p).all():
        p = np.ones(len(m.params))
    return ft.fit(m, x[ok], y[ok], p, sigma=sigma[:n][ok] if sigma is not None else None)
