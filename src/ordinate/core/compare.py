"""Which function describes the data best?"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from . import fitting as ft

# Functions that contain a simpler one, so that an F test says whether the extra parameters are worth it.
NESTED = [("Linear", "Polynomial, order 2"), ("Polynomial, order 2", "Polynomial, order 3"), ("Polynomial, order 3", "Polynomial, order 4"),
          ("Michaelis-Menten", "Hill")]


@dataclass
class Candidate:
    kind: str                # as in the Fit window
    npeaks: int = 2
    expr: str = ""
    result: ft.FitResult | None = None
    problem: str = ""
    aicc: float = np.inf
    bic: float = np.inf
    weight: float = 0.0      # chance that it is the best of those compared

    @property
    def reliable(self) -> bool:
        return self.result is not None and not any("converge" in w or "depend on each other" in w for w in self.result.warnings)

    @property
    def name(self) -> str:
        if self.kind.startswith("Multiple peaks: "):
            return f"{self.npeaks} {self.kind.split(': ')[1]} peak{'s' if self.npeaks > 1 else ''} + line"
        return self.kind if self.kind in ft.MODELS else f"y = {self.expr}"

    def model(self) -> ft.Model:
        if self.kind.startswith("Multiple peaks: "):
            return ft.multipeak(self.kind.split(": ")[1], self.npeaks)
        return ft.MODELS[self.kind] if self.kind in ft.MODELS else ft.custom(self.expr)


def compare(candidates: list[Candidate], x, y, sigma=None, absolute=False) -> list[Candidate]:
    """Fit each and put the best first. All are fitted to the same points."""
    ok = np.isfinite(x) & np.isfinite(y)
    if sigma is not None:
        ok &= np.isfinite(sigma) & (sigma > 0)
        sigma = sigma[ok]
    x, y = x[ok], y[ok]
    for c in candidates:
        c.result, c.problem, c.aicc, c.bic, c.weight = None, "", np.inf, np.inf, 0.0
        try:
            m = c.model()
            with np.errstate(all="ignore"):
                start = np.array(m.guess(x, y), float)
            if len(start) != len(m.params) or not np.isfinite(start).all():
                start = np.ones(len(m.params))
            r = ft.fit(m, x, y, start, sigma=sigma, absolute_sigma=absolute)
        except Exception as exc:
            c.problem = str(exc) or type(exc).__name__
            continue
        n, k = len(x), len(m.params)
        if sigma is not None and absolute:
            base = r.chi2
        else:
            k += 1                       # the scatter is estimated too
            w = 1 / sigma**2 if sigma is not None else 1.0
            floor = 1e-30 * float(np.sum(w * y**2)) + 1e-300     # an exact fit
            base = n * np.log(max(r.chi2, floor) / n)
        if n - k - 1 <= 0:
            c.problem = "too few points for so many parameters"
            continue
        c.result, c.problem = r, "; ".join(r.warnings)
        c.aicc, c.bic = base + 2 * k + 2 * k * (k + 1) / (n - k - 1), base + k * np.log(n)
    done = [c for c in candidates if c.reliable]
    if done:
        best = min(c.aicc for c in done)
        raw = [np.exp(-(c.aicc - best) / 2) for c in done]
        for c, w in zip(done, raw):
            c.weight = float(w / sum(raw))
    return sorted(candidates, key=lambda c: (not c.reliable, c.aicc))


def f_tests(candidates: list[Candidate]) -> list[str]:
    by = {c.kind: c.result for c in candidates if c.reliable}
    out = []
    for small, big in NESTED:
        a, b = by.get(small), by.get(big)
        if a and b and b.dof > 0 and a.dof > b.dof and b.chi2 > 0:
            f = max(0.0, (a.chi2 - b.chi2) / (a.dof - b.dof) / (b.chi2 / b.dof))
            p = stats.f.sf(f, a.dof - b.dof, b.dof)
            out.append(f"{big} instead of {small}: F = {f:.4g}, p = {p:.4g}, {'worth it' if p < 0.05 else 'not worth it'}")
    return out


def table(candidates: list[Candidate]) -> list[list[str]]:
    best = next((c.aicc for c in candidates if c.result), np.inf)      # they come sorted
    rows = [["Function", "Parameters", "Chance it is best", "ΔAICc", "BIC", "Adj. R²", "Note"]]
    for c in candidates:
        r = c.result
        chance = "unreliable fit" if not c.reliable else f"{100 * c.weight:.1f} %" if c.weight >= 0.0005 else "< 0.1 %"
        rows.append([c.name, *([str(len(r.model.params)), chance, f"{c.aicc - best:.2f}", f"{c.bic:.2f}", f"{r.adj_r2:.5f}"] if r else [""] * 5), c.problem])
    return rows
