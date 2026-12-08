"""Fit one function to several data sets at once, with some parameters shared by all of them."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from . import fitting as ft


@dataclass
class GlobalResult:
    model: ft.Model
    labels: list[str]
    shared: list[bool]
    whole: ft.FitResult          # of all data sets together
    parts: list[ft.FitResult]    # one for each data set, with the parameters that apply to it
    test: str = ""               # whether sharing is justified

    def report(self) -> str:
        w = self.whole
        out = [f"Global fit of {len(self.labels)} data sets", f"Model   {self.model.name}", f"y = {self.model.expr}", "",
               f"{'Parameter':<12}{'Data set':<22}{'Value':>16}{'Std. error':>14}{'95% low':>15}{'95% high':>15}"]
        for j, name in enumerate(self.model.params):
            for label, p in list(zip(self.labels, self.parts))[:1 if self.shared[j] else None]:
                v, e, who = p.values[j], p.errors[j], "shared by all" if self.shared[j] else label[:20]
                if p.free[j]:
                    out.append(f"{name:<12}{who:<22}{v:>16.8g}{e:>14.5g}{v - w.tcrit * e:>15.7g}{v + w.tcrit * e:>15.7g}")
                else:
                    out.append(f"{name:<12}{who:<22}{v:>16.8g}{'fixed':>14}")
        out += ["", f"Points             {len(w.x)}", f"Free parameters    {int(w.free.sum())}", f"Degrees of freedom {w.dof}",
                f"Chi-square         {w.chi2:.8g}", f"Reduced chi-square {w.red_chi2:.8g}", f"R-square           {w.r2:.8f}",
                f"AIC                {w.aic:.6g}", f"BIC                {w.bic:.6g}", "", "R-square of each data set"]
        out += [f"  {label[:30]:<32}{p.r2:.6f}" for label, p in zip(self.labels, self.parts)]
        if self.test:
            out += ["", self.test]
        return "\n".join(out + [f"Warning: {t}" for t in w.warnings])


def _clean(x, y, s):
    n = min([len(x), len(y)] + ([len(s)] if s is not None else []))
    x, y, s = np.asarray(x[:n], float), np.asarray(y[:n], float), None if s is None else np.asarray(s[:n], float)
    ok = np.isfinite(x) & np.isfinite(y)
    if s is not None:
        ok &= np.isfinite(s) & (s > 0)
    return x[ok], y[ok], None if s is None else s[ok]


def _guess(model, x, y):
    try:
        with np.errstate(all="ignore"):
            g = np.array(model.guess(x, y), float)
        if len(g) == len(model.params) and np.isfinite(g).all():
            return g
    except Exception:
        pass
    return np.ones(len(model.params))


def fit(model: ft.Model, sets, labels, shared, start=None, fixed=None, lower=None, upper=None, absolute=False, seed=None) -> GlobalResult:
    """sets: (x, y, sigma or None) of each data set. start: one value per parameter, None = estimate it.
    seed: values of all parameters from an earlier fit, also tried as a start."""
    k, n = len(model.params), len(sets)
    if n < 2:
        raise ValueError("Choose at least two data sets")
    sets = [_clean(*s) for s in sets]
    for label, s in zip(labels, sets):
        if len(s[0]) == 0:
            raise ValueError(f"{label} has no usable points in this range")
    weighted = [s[2] is not None for s in sets]
    if any(weighted) and not all(weighted):
        raise ValueError("Some of the data sets have no error column, so they cannot be weighted by errors")
    start = list(start or [None] * k)
    fixed = np.array(fixed if fixed is not None else [False] * k, bool)
    for j in np.flatnonzero(fixed):
        if start[j] is None:
            raise ValueError(f"Type the value at which {model.params[j]} is fixed")
    lo, hi = ft.default_bounds(model)
    lo = lo if lower is None else np.asarray(lower, float)
    hi = hi if upper is None else np.asarray(upper, float)
    shared = [bool(s) or bool(f) for s, f in zip(shared, fixed)]
    # place[i][j]: where parameter j of data set i is among all parameters
    place, names = np.empty((n, k), int), []
    for j, name in enumerate(model.params):
        for i in range(n):
            if i == 0 or not shared[j]:
                names.append(name if shared[j] else f"{name} of {labels[i]}")
            place[i, j] = len(names) - 1
    owner = {int(place[i, j]): j for i in range(n) for j in range(k)}
    per = np.array([owner[q] for q in range(len(names))])

    guesses, alone = [], []
    for x, y, s in sets:
        g = np.array([a if b is None else b for a, b in zip(_guess(model, x, y), start)], float)
        guesses.append(g)
        try:
            alone.append(ft.fit(model, x, y, g, fixed, lo, hi, s, absolute))
        except Exception:
            alone.append(None)

    def joined(rows):
        rows = np.array(rows)
        return np.array([np.median(rows[:, per[q]]) if shared[per[q]] else rows[np.flatnonzero(place[:, per[q]] == q)[0], per[q]] for q in range(len(names))])

    starts = [joined([r.values if r is not None and np.isfinite(r.values).all() else g for r, g in zip(alone, guesses)]), joined(guesses)]
    if seed is not None and len(seed) == len(names):
        starts.append(np.where(fixed[per], starts[0], np.asarray(seed, float)))
    edges = np.cumsum([0] + [len(s[0]) for s in sets])
    cuts = [slice(a, b) for a, b in zip(edges, edges[1:])]

    def func(x, *p):
        p = np.asarray(p)
        return np.concatenate([np.broadcast_to(model.func(x[c], *p[place[i]]), c.stop - c.start) for i, c in enumerate(cuts)])

    X, Y = (np.concatenate([s[j] for s in sets]) for j in (0, 1))
    S = np.concatenate([s[2] for s in sets]) if all(weighted) else None
    combined = ft.Model(model.name, model.expr, names, func, lambda x, y: starts[0])
    whole, problem = None, None
    for p0 in starts:
        try:
            r = ft.fit(combined, X, Y, p0, fixed[per], lo[per], hi[per], S, absolute)
            if whole is None or r.objective < whole.objective:
                whole = r
        except (ValueError, np.linalg.LinAlgError) as exc:
            problem = problem or exc
    if whole is None:
        raise problem
    parts = []
    for i, (x, y, s) in enumerate(sets):
        at = place[i]
        v = whole.values[at]
        with np.errstate(all="ignore"):
            res = y - np.broadcast_to(model.func(x, *v), y.shape)
        w = 1 / s**2 if s is not None else np.ones(len(x))
        chi2, tss = float(np.sum(w * res**2)), float(np.sum(w * (y - np.sum(w * y) / np.sum(w)) ** 2))
        parts.append(ft.FitResult(model, v, whole.errors[at], whole.cov[np.ix_(at, at)], whole.free[at], x, y, s, whole.dof, chi2,
                                  1 - chi2 / tss if tss > 0 else np.nan, np.nan, np.nan, np.nan, whole.scale[at], whole.cov_scale, []))
    return GlobalResult(model, list(labels), shared, whole, parts, _test(whole, alone, absolute and S is not None, any(s and not f for s, f in zip(shared, fixed))))


def _test(whole, alone, absolute, sharing) -> str:
    """Does sharing parameters make the fit significantly worse than fitting each data set on its own?"""
    if not sharing or any(r is None or r.warnings for r in alone):
        return ""
    chi2, dof = sum(r.chi2 for r in alone), sum(r.dof for r in alone)
    d = whole.dof - dof
    if d <= 0 or dof <= 0 or chi2 <= 0 or whole.chi2 < chi2 * (1 - 1e-9):
        return ""
    more = max(0.0, whole.chi2 - chi2)
    p = stats.chi2.sf(more, d) if absolute else stats.f.sf(more / d / (chi2 / dof), d, dof)
    return (f"Sharing compared with separate fits: p = {p:.4g}. "
            + ("The shared values fit significantly worse: the data sets seem to differ." if p < 0.05 else "The shared values fit about as well."))
