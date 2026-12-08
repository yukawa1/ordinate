"""Nonlinear least-squares curve fitting."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import optimize, signal, special, stats

from . import formula as fx

SQ = 4 * np.log(2)


@dataclass
class Model:
    name: str
    expr: str
    params: list[str]
    func: Callable
    guess: Callable
    derived: Callable | None = None   # params dict -> {name: value}


@dataclass
class FitResult:
    model: Model
    values: np.ndarray
    errors: np.ndarray
    cov: np.ndarray
    free: np.ndarray
    x: np.ndarray
    y: np.ndarray
    sigma: np.ndarray | None
    dof: int
    chi2: float
    r2: float
    adj_r2: float
    aic: float
    bic: float
    scale: np.ndarray
    cov_scale: float
    warnings: list[str]
    robust: np.ndarray | None = None   # weight from 0 to 1 that each point kept
    objective: float = 0.0             # smaller is better, between fits of the same data

    @property
    def red_chi2(self) -> float:
        return self.chi2 / self.dof if self.dof > 0 else np.nan

    @property
    def tcrit(self) -> float:
        return float(stats.t.ppf(0.975, self.dof)) if self.dof > 0 else np.nan

    def predict(self, x):
        return np.broadcast_to(self.model.func(x, *self.values), np.shape(x)).astype(float)

    def bands(self, x):
        """Half-widths of the 95 % confidence and prediction bands."""
        idx = np.flatnonzero(self.free)
        jac = np.empty((len(x), len(idx)))
        for k, j in enumerate(idx):
            h = 1e-5 * self.scale[j]
            up, dn = self.values.copy(), self.values.copy()
            up[j] += h
            dn[j] -= h
            jac[:, k] = (self.model.func(x, *up) - self.model.func(x, *dn)) / (2 * h)
        var = np.einsum("ij,jk,ik->i", jac, self.cov[np.ix_(idx, idx)], jac)
        # Scatter of a new point: measured variance, or the mean given variance when errors are absolute.
        noise = self.cov_scale if self.sigma is None else self.cov_scale * np.mean(self.sigma**2)
        return self.tcrit * np.sqrt(var), self.tcrit * np.sqrt(var + noise)

    def report(self, title="") -> str:
        out = [f"Curve fit: {title}" if title else "Curve fit", f"Model   {self.model.name}",
               f"y = {self.model.expr}", "",
               f"{'Parameter':<12}{'Value':>16}{'Std. error':>14}{'95% low':>15}{'95% high':>15}"]
        for n, v, e, f in zip(self.model.params, self.values, self.errors, self.free):
            if not f:
                out.append(f"{n:<12}{v:>16.8g}{'fixed':>14}")
            else:
                d = self.tcrit * e
                out.append(f"{n:<12}{v:>16.8g}{e:>14.5g}{v - d:>15.7g}{v + d:>15.7g}")
        if self.model.derived:
            out += ["", "Derived"]
            for n, v in self.model.derived(dict(zip(self.model.params, self.values))).items():
                out.append(f"{n:<12}{v:>16.8g}")
        out += ["", f"Points             {len(self.x)}", f"Degrees of freedom {self.dof}",
                f"Chi-square         {self.chi2:.8g}", f"Reduced chi-square {self.red_chi2:.8g}",
                f"R-square           {self.r2:.8f}", f"Adj. R-square      {self.adj_r2:.8f}",
                f"AIC                {self.aic:.6g}", f"BIC                {self.bic:.6g}"]
        if self.robust is not None:
            out += ["", f"Robust fit: {int((self.robust < 0.5).sum())} of {len(self.x)} points lost more than half of their weight",
                    "Chi-square and R-square use these weights. AIC and BIC do not apply."]
        out += [f"Warning: {w}" for w in self.warnings]
        return "\n".join(out)


# ---- starting values ------------------------------------------------------------
def _span(x):
    return (np.ptp(x) or 1.0)


def _peak(x, y):
    base = np.median(y)
    i = np.argmax(np.abs(y - base))
    base = float(np.min(y) if y[i] > base else np.max(y))
    h = y[i] - base
    above = x[np.abs(y - base) > abs(h) / 2]
    w = np.ptp(above) if len(above) > 1 else _span(x) / 10
    return [base, x[i], w or _span(x) / 10, h]


def _line(x, y):
    b, a = np.polyfit(x, y, 1)
    return [a, b]


def _decay(x, y):
    o = np.argsort(x)
    x, y = x[o], y[o]
    y0, a = y[-1], y[0] - y[-1]
    i = np.argmin(np.abs(y - y0 - a / np.e))
    t = abs(x[i] - x[0]) or _span(x) / 3
    return [y0, a * np.exp(np.clip(x[0] / t, -50, 50)), t]


def _sigmoid(x, y):
    o = np.argsort(x)
    x, y = x[o], y[o]
    mid = x[np.argmin(np.abs(y - (y[0] + y[-1]) / 2))]
    return [y[0], y[-1], mid, _span(x) / 10]


def _logistic(x, y):
    a1, a2, mid, _ = _sigmoid(x, y)
    return [a1, a2, mid if mid > 0 else max(np.median(x), 1e-12), 1.0]


def _power(x, y):
    m = (x > 0) & (y > 0)
    if m.sum() < 2:
        return [1.0, 1.0]
    b, a = np.polyfit(np.log(x[m]), np.log(y[m]), 1)
    return [np.exp(a), b]


def _sine(x, y):
    o = np.argsort(x)
    x, y = x[o], y[o]
    n = max(len(x), 16)
    g = np.interp(np.linspace(x[0], x[-1], n), x, y)
    amp = np.abs(np.fft.rfft(g - g.mean(), 8 * n))
    f = np.fft.rfftfreq(8 * n, _span(x) / (n - 1))[np.argmax(amp[1:]) + 1]
    s, c = np.linalg.lstsq(np.c_[np.sin(2*np.pi*f*x), np.cos(2*np.pi*f*x)], y - y.mean(), rcond=None)[0]
    return [y.mean(), np.hypot(s, c), 1 / f, np.arctan2(c, s)]


# ---- line shapes (all in height and FWHM) ---------------------------------------
def gauss(x, xc, w, h):
    return h * np.exp(-SQ * ((x - xc) / w) ** 2)


def lorentz(x, xc, w, h):
    return h / (1 + 4 * ((x - xc) / w) ** 2)


def pvoigt(x, xc, w, h, mu):
    return mu * lorentz(x, xc, w, h) + (1 - mu) * gauss(x, xc, w, h)


def voigt(x, xc, wG, wL, h):
    s, g = abs(wG) / np.sqrt(2 * SQ), abs(wL) / 2
    return h * special.voigt_profile(x - xc, s, g) / special.voigt_profile(0, s, g)


_GA, _LA = np.sqrt(np.pi / SQ), np.pi / 2


def _area(shape, p, k=""):
    w, h = abs(p[f"w{k}"]), p[f"H{k}"]
    if shape == "gauss":
        return h * w * _GA
    if shape == "lorentz":
        return h * w * _LA
    return h * w * (p[f"mu{k}"] * _LA + (1 - p[f"mu{k}"]) * _GA)


def _poly(n):
    names = [f"a{k}" for k in range(n + 1)]
    return Model(f"Polynomial, order {n}", " + ".join(["a0", "a1*x"] + [f"a{k}*x^{k}" for k in range(2, n + 1)]),
                 names, lambda x, *p: np.polynomial.polynomial.polyval(x, p),
                 lambda x, y: list(np.polynomial.Polynomial.fit(x, y, n).convert().coef))


MODELS: dict[str, Model] = {m.name: m for m in [
    Model("Linear", "a + b*x", ["a", "b"], lambda x, a, b: a + b * x, _line),
    _poly(2), _poly(3), _poly(4),
    Model("Gaussian", "y0 + H*exp(-4 ln2 (x-xc)^2/w^2)", ["y0", "xc", "w", "H"],
          lambda x, y0, *p: y0 + gauss(x, *p), _peak, lambda p: {"Area": _area("gauss", p)}),
    Model("Lorentzian", "y0 + H/(1 + 4 (x-xc)^2/w^2)", ["y0", "xc", "w", "H"],
          lambda x, y0, *p: y0 + lorentz(x, *p), _peak, lambda p: {"Area": _area("lorentz", p)}),
    Model("Pseudo-Voigt", "y0 + H*[mu*Lorentz(xc,w) + (1-mu)*Gauss(xc,w)]", ["y0", "xc", "w", "H", "mu"],
          lambda x, y0, *p: y0 + pvoigt(x, *p), lambda x, y: _peak(x, y) + [0.5],
          lambda p: {"Area": _area("pvoigt", p)}),
    Model("Voigt", "y0 + H*Voigt(xc, wG, wL)/Voigt(0)", ["y0", "xc", "wG", "wL", "H"],
          lambda x, y0, *p: y0 + voigt(x, *p),
          lambda x, y: (lambda g: [g[0], g[1], g[2] * .6, g[2] * .6, g[3]])(_peak(x, y))),
    Model("Exponential decay", "y0 + A*exp(-x/t)", ["y0", "A", "t"],
          lambda x, y0, A, t: y0 + A * np.exp(-x / t), _decay),
    Model("Double exponential decay", "y0 + A1*exp(-x/t1) + A2*exp(-x/t2)", ["y0", "A1", "t1", "A2", "t2"],
          lambda x, y0, A1, t1, A2, t2: y0 + A1 * np.exp(-x / t1) + A2 * np.exp(-x / t2),
          lambda x, y: (lambda g: [g[0], g[1] / 2, g[2] / 2, g[1] / 2, g[2] * 2])(_decay(x, y))),
    Model("Exponential saturation", "A*(1 - exp(-k*x))", ["A", "k"],
          lambda x, A, k: A * (1 - np.exp(-k * x)), lambda x, y: [1.5 * np.max(y), 1 / _span(x)]),
    Model("Boltzmann sigmoid", "A2 + (A1-A2)/(1 + exp((x-x0)/dx))", ["A1", "A2", "x0", "dx"],
          lambda x, A1, A2, x0, dx: A2 + (A1 - A2) * special.expit(-(x - x0) / dx), _sigmoid),
    Model("Logistic (dose response)", "A2 + (A1-A2)/(1 + (x/x0)^p)", ["A1", "A2", "x0", "p"],
          lambda x, A1, A2, x0, p: A2 + (A1 - A2) / (1 + (x / x0) ** p), _logistic),
    Model("Michaelis-Menten", "Vmax*x/(Km + x)", ["Vmax", "Km"],
          lambda x, V, K: V * x / (K + x), lambda x, y: [1.2 * np.max(y), np.median(x)]),
    Model("Hill", "Vmax*x^n/(k^n + x^n)", ["Vmax", "k", "n"],
          lambda x, V, k, n: V * x**n / (k**n + x**n), lambda x, y: [1.1 * np.max(y), np.median(x), 1.0]),
    Model("Power law", "a*x^b", ["a", "b"], lambda x, a, b: a * x**b, _power),
    Model("Sine", "y0 + A*sin(2 pi x/T + phi)", ["y0", "A", "T", "phi"],
          lambda x, y0, A, T, phi: y0 + A * np.sin(2 * np.pi * x / T + phi), _sine),
]}

SHAPES = {"Gaussian": ("gauss", gauss, ["xc", "w", "H"]), "Lorentzian": ("lorentz", lorentz, ["xc", "w", "H"]),
          "Pseudo-Voigt": ("pvoigt", pvoigt, ["xc", "w", "H", "mu"])}


def multipeak(shape: str, n: int) -> Model:
    """n peaks of one shape on a linear baseline."""
    key, f, base = SHAPES[shape]
    k = len(base)
    names = ["y0", "slope"] + [f"{b}{i}" for i in range(1, n + 1) for b in base]

    def func(x, y0, slope, *p):
        return y0 + slope * x + sum(f(x, *p[k * i: k * i + k]) for i in range(n))

    def guess(x, y):
        o = np.argsort(x)
        xs, ys = x[o], y[o]
        lo = np.min(ys)
        pk, pr = signal.find_peaks(np.r_[lo, ys, lo], prominence=0)
        pk = pk - 1
        best = pk[np.argsort(pr["prominences"])[::-1][:n]]
        wid = {}
        if len(best):
            for i, w in zip(best, signal.peak_widths(ys, best, 0.5)[0]):
                wid[i] = w * _span(xs) / max(len(xs) - 1, 1)
        cand = sorted(best, key=lambda i: xs[i])
        p = [float(lo), 0.0]
        fill = np.linspace(xs[0], xs[-1], n + 2)[1:-1]
        for i in range(n):
            if i < len(cand):
                c = cand[i]
                q = [xs[c], wid[c] or _span(xs) / (10 * n), ys[c] - lo]
            else:
                q = [fill[i], _span(xs) / (5 * n), np.ptp(ys) / 4]
            p += q + ([0.5] if key == "pvoigt" else [])
        return p

    return Model(f"{n} x {shape} + linear baseline", f"y0 + slope*x + sum of {n} {shape} peaks", names, func, guess,
                 lambda p: {f"Area{i}": _area(key, p, str(i)) for i in range(1, n + 1)})


def custom(expr: str) -> Model:
    params = [n for n in fx.names(expr) if n != "x"]
    if not params:
        raise fx.FormulaError("The function needs at least one parameter besides x")

    def func(x, *p):
        return np.broadcast_to(fx.evaluate(expr, {"x": x, **dict(zip(params, p))}), np.shape(x))

    func(np.array([1.0, 2.0]), *np.ones(len(params)))
    return Model("Custom", expr, params, func, lambda x, y: [1.0] * len(params))


def default_bounds(model: Model) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.full(len(model.params), -np.inf), np.full(len(model.params), np.inf)
    if model.name != "Custom":
        for i, p in enumerate(model.params):
            if p.startswith("mu"):
                lo[i], hi[i] = 0, 1
            elif p[0] == "w":
                lo[i] = 0
            elif p == "x0" and model.name.startswith("Logistic") or p == "k" and model.name == "Hill":
                lo[i] = 0
    return lo, hi


# ---- robust fitting ---------------------------------------------------------------
ROBUST = {"": "Count every point fully", "huber": "Reduce the weight of outliers (Huber)", "tukey": "Ignore far outliers (Tukey)"}


def _psi(kind, u):
    """Influence function and its slope; efficient to 95 % for normal errors."""
    if kind == "huber":
        return np.clip(u, -1.345, 1.345), (np.abs(u) <= 1.345).astype(float)
    t = (u / 4.685) ** 2
    inside = t < 1
    return np.where(inside, u * (1 - t) ** 2, 0), np.where(inside, (1 - t) * (1 - 5 * t), 0)


def _reweight(residual, sol, kind, lo, hi, known, k):
    """Iteratively reweighted least squares. Tukey starts from the Huber solution, as it can settle in the wrong place."""
    def spread_of(r):
        if known:
            return known
        s = 1.4826 * np.sort(np.abs(r))[k:][max(0, (len(r) - k) // 2)] if len(r) > k else 0.0
        return max(float(s), 1e-9 * (float(np.max(np.abs(r))) or 1.0), 1e-12)

    s = spread_of(residual(sol.x))
    q = optimize.least_squares(residual, sol.x, bounds=(lo, hi), x_scale="jac", loss="soft_l1", f_scale=s, max_nfev=500).x
    w = np.ones(len(residual(q)))
    for step in ["huber"] * 30 + (["tukey"] * 50 if kind == "tukey" else []):
        r = residual(q)
        s = spread_of(r)
        u = r / s
        psi, _ = _psi(step, u)
        w = np.divide(psi, u, out=np.ones_like(u), where=np.abs(u) > 1e-9)
        new = optimize.least_squares(lambda z: residual(z) * np.sqrt(w), q, bounds=(lo, hi), x_scale="jac", ftol=1e-12, xtol=1e-12, gtol=None,
                                     max_nfev=200)
        moved = np.max(np.abs(new.x - q) / (np.abs(q) + 1e-9))
        q = new.x
        if moved < 1e-8 and step == kind:
            break
    plain = optimize.least_squares(residual, q, bounds=(lo, hi), x_scale="jac", jac="3-point", max_nfev=1)  # for the unweighted Jacobian
    plain.x, plain.status, plain.active_mask = q, new.status, new.active_mask
    r = residual(q)
    s = spread_of(r)
    psi, _ = _psi(kind, r / s)
    u = r / s
    return plain, np.clip(np.divide(psi, u, out=np.ones_like(u), where=np.abs(u) > 1e-9), 0, 1), s


def fit(model: Model, x, y, p0, fixed=None, lower=None, upper=None, sigma=None, absolute_sigma=False,
        robust="") -> FitResult:
    x, y, p0 = (np.asarray(a, dtype=float) for a in (x, y, p0))
    ok = np.isfinite(x) & np.isfinite(y)
    if sigma is not None:
        sigma = np.asarray(sigma, dtype=float)
        ok &= np.isfinite(sigma) & (sigma > 0)
        sigma = sigma[ok]
    x, y = x[ok], y[ok]
    n = len(p0)
    free = ~np.asarray(fixed, dtype=bool) if fixed is not None else np.ones(n, dtype=bool)
    k = int(free.sum())
    if k == 0:
        raise ValueError("All parameters are fixed")
    if len(x) < k:
        raise ValueError(f"{len(x)} usable points are not enough for {k} free parameters")
    lo, hi = default_bounds(model)
    lo = lo if lower is None else np.asarray(lower, float)
    hi = hi if upper is None else np.asarray(upper, float)
    if np.any(lo[free] >= hi[free]):
        raise ValueError("Each lower bound must be below its upper bound")

    def f(p):
        with np.errstate(all="ignore"):
            return np.asarray(model.func(x, *p), dtype=float)

    p0 = p0.copy()
    p0[free] = np.clip(p0[free], lo[free], hi[free])
    f0 = f(p0)
    if not np.all(np.isfinite(f0)):
        raise ValueError("The function has no value at some points with these starting parameters")
    # Work in scaled parameters so that 1e-17 fluxes and 1e6 temperatures both converge.
    ys = float(np.std(y)) or float(np.max(np.abs(y))) or 1.0
    scale = np.abs(p0)
    for j in np.flatnonzero(scale == 0):
        q = p0.copy()
        q[j] = 1.0
        d = f(q) - f0
        r = np.sqrt(np.mean(d**2)) if np.all(np.isfinite(d)) else 0
        scale[j] = ys / r if r > 0 else 1.0
    w = 1 / sigma if sigma is not None else np.full(len(x), 1 / ys)

    def residual(q):
        p = p0.copy()
        p[free] = q * scale[free]
        r = (f(p) - y) * w
        return np.where(np.isfinite(r), r, 1e30)

    sol = optimize.least_squares(residual, p0[free] / scale[free], bounds=(lo[free] / scale[free], hi[free] / scale[free]),
                                 x_scale="jac", jac="3-point", ftol=1e-13, xtol=1e-13, gtol=None,
                                 max_nfev=2000)
    rw, spread = None, None
    if robust:
        sol, rw, spread = _reweight(residual, sol, robust, lo[free] / scale[free], hi[free] / scale[free],
                                    1.0 if sigma is not None and absolute_sigma else None, k)
    notes = []
    if sol.status == 0:
        notes.append("the fit did not converge; try other starting values")
    values = p0.copy()
    values[free] = sol.x * scale[free]
    if np.any(sol.active_mask):
        hit = [p for p, a in zip(np.array(model.params)[free], sol.active_mask) if a]
        notes.append(f"at a bound, so standard errors are not reliable: {', '.join(hit)}")
    resid = y - f(values)
    weights = 1 / sigma**2 if sigma is not None else np.ones(len(x))
    if rw is not None:
        weights = weights * rw
    chi2 = float(np.sum(weights * resid**2))
    dof = len(x) - k
    _, s, vt = np.linalg.svd(sol.jac, full_matrices=False)
    cov = np.zeros((n, n))
    cov_scale = np.nan
    if s[-1] <= s[0] * 1e-10:
        notes.append("the parameters depend on each other; standard errors are undefined")
        cov[np.ix_(free, free)] = np.nan
    else:
        c = (vt.T / s**2) @ vt
        if sigma is None:
            c = c / ys**2  # undo the 1/ys residual scaling
        cov_scale = 1.0 if (sigma is not None and absolute_sigma) else (chi2 / dof if dof > 0 else np.nan)
        if rw is not None:  # asymptotic covariance of an M-estimator
            u = residual(sol.x) / spread
            psi, slope = _psi(robust, u)
            cov_scale = (spread * (ys if sigma is None else 1.0)) ** 2
            c = c * (np.sum(psi**2) / max(dof, 1)) / max(float(np.mean(slope)), 1e-6) ** 2
        sf = scale[free]
        cov[np.ix_(free, free)] = c * np.outer(sf, sf) * cov_scale
    mean = np.sum(weights * y) / np.sum(weights)
    tss = float(np.sum(weights * (y - mean) ** 2))
    r2 = 1 - chi2 / tss if tss > 0 else np.nan
    N = len(x)
    with np.errstate(divide="ignore"):
        ll = N * np.log(chi2 / N)
    return FitResult(model, values, np.sqrt(np.diag(cov)), cov, free, x, y, sigma, dof, chi2, r2,
                     1 - (1 - r2) * (N - 1) / dof if dof > 0 else np.nan,
                     np.nan if rw is not None else ll + 2 * (k + 1), np.nan if rw is not None else ll + (k + 1) * np.log(N),
                     np.maximum(np.abs(values), scale), cov_scale, notes, rw, chi2 if rw is None else spread)
