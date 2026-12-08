"""Signal processing and statistics. Every operation takes x, y and returns named columns."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy import integrate, interpolate, ndimage, signal, sparse, stats
from scipy.sparse.linalg import spsolve


@dataclass
class Param:
    name: str
    label: str
    default: object          # int, float, or the first entry of choices
    choices: list | None = None
    low: float = -1e12
    high: float = 1e12


@dataclass
class Op:
    name: str
    run: Callable            # (x, y, **params) -> [(column name, role, values), ...]
    params: list[Param] = field(default_factory=list)
    plot: str = "line"
    overlay: bool = True     # draw on the source graph rather than a new one


def clean(x, y, sort=True, unique=True):
    n = min(len(x), len(y))
    x, y = np.asarray(x[:n], float), np.asarray(y[:n], float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        raise ValueError("At least 3 points with numbers in both X and Y are needed")
    if sort:
        o = np.argsort(x, kind="stable")
        x, y = x[o], y[o]
    if unique:
        ux, inv = np.unique(x, return_inverse=True)
        if len(ux) < len(x):
            y = np.bincount(inv, y) / np.bincount(inv)
            x = ux
        if len(x) < 3:
            raise ValueError("At least 3 different X values are needed")
    return x, y


def smooth(x, y, method, window, order):
    x, y = clean(x, y)
    window = min(int(window) | 1, len(y) if len(y) % 2 else len(y) - 1)
    if method == "Savitzky-Golay":
        if order >= window:
            raise ValueError("The window must be larger than the polynomial order")
        out = signal.savgol_filter(y, window, int(order))
    elif method == "Moving average":
        out = ndimage.uniform_filter1d(y, window, mode="nearest")
    else:
        out = ndimage.median_filter(y, window, mode="nearest")
    return [("X", "X", x), ("Smoothed", "Y", out)]


def derivative(x, y, order):
    x, y = clean(x, y)
    for _ in range(int(order)):
        y = np.gradient(y, x, edge_order=2)
    return [("X", "X", x), ("Derivative", "Y", y)]


def integral(x, y):
    x, y = clean(x, y)
    return [("X", "X", x), ("Integral", "Y", integrate.cumulative_trapezoid(y, x, initial=0))]


def interp(x, y, method, points):
    x, y = clean(x, y)
    g = np.linspace(x[0], x[-1], int(points))
    f = {"Linear": lambda: np.interp(g, x, y), "Cubic spline": lambda: interpolate.CubicSpline(x, y)(g),
         "Akima": lambda: interpolate.Akima1DInterpolator(x, y)(g),
         "Monotone (PCHIP)": lambda: interpolate.PchipInterpolator(x, y)(g)}[method]
    return [("X", "X", g), ("Interpolated", "Y", f())]


def _step(x):
    d = np.diff(x)
    if np.ptp(d) > 0.01 * np.mean(d):
        raise ValueError("X values must be evenly spaced. Run Analysis > Interpolate first.")
    return float(np.mean(d))


def fft(x, y, window, detrend):
    x, y = clean(x, y)
    dt, n = _step(x), len(y)
    if detrend == "Mean":
        y = y - y.mean()
    elif detrend == "Linear trend":
        y = signal.detrend(y)
    w = signal.get_window(window.lower() if window != "None" else "boxcar", n)
    z = np.fft.rfft(y * w) / w.sum()
    amp = np.abs(z)
    amp[1:(None if n % 2 else -1)] *= 2
    return [("Frequency", "X", np.fft.rfftfreq(n, dt)), ("Amplitude", "Y", amp), ("Phase (deg)", "Y", np.degrees(np.angle(z)))]


def filt(x, y, kind, cutoff, order):
    x, y = clean(x, y)
    nyq = 0.5 / _step(x)
    if not 0 < cutoff < nyq:
        raise ValueError(f"The cutoff must be between 0 and {nyq:.6g} (half the sampling frequency)")
    sos = signal.butter(int(order), cutoff / nyq, "low" if kind == "Low-pass" else "high", output="sos")
    return [("X", "X", x), ("Filtered", "Y", signal.sosfiltfilt(sos, y))]


def baseline(x, y, smoothness, asymmetry):
    """Asymmetric least squares (Eilers)."""
    x, y = clean(x, y)
    n, s = len(y), np.max(np.abs(y)) or 1.0
    v = y / s
    D = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    P = 10.0**smoothness * (D.T @ D)
    w = np.ones(n)
    for _ in range(50):
        z = spsolve((sparse.diags(w) + P).tocsc(), w * v)
        new = np.where(v > z, asymmetry, 1 - asymmetry)
        if np.array_equal(new, w):
            break
        w = new
    return [("X", "X", x), ("Baseline", "Y", z * s), ("Subtracted", "Y", y - z * s)]


def peaks(x, y, prominence):
    x, y = clean(x, y)
    i, pr = signal.find_peaks(y, prominence=np.ptp(y) * prominence / 100)
    if not len(i):
        raise ValueError("No peaks found. Try a lower prominence.")
    _, _, left, right = signal.peak_widths(y, i, 0.5)
    k = np.arange(len(x))
    return [("Peak X", "X", x[i]), ("Peak Y", "Y", y[i]),
            ("FWHM", "None", np.interp(right, k, x) - np.interp(left, k, x)),
            ("Prominence", "None", pr["prominences"])]


def normalize(x, y, method):
    x, y = clean(x, y, unique=False)
    d = {"0 to 1": (y.min(), np.ptp(y)), "Maximum = 1": (0, y.max()), "Z-score": (y.mean(), y.std(ddof=1)),
         "Area = 1": (0, abs(np.trapezoid(y, x)))}[method]
    if not d[1]:
        raise ValueError("These values cannot be normalized this way (division by zero)")
    return [("X", "X", x), ("Normalized", "Y", (y - d[0]) / d[1])]


OPS = [
    Op("Smooth", smooth, [Param("method", "Method", "Savitzky-Golay", ["Savitzky-Golay", "Moving average", "Median"]),
                          Param("window", "Window (points)", 11, low=3, high=9999), Param("order", "Polynomial order", 2, low=0, high=9)]),
    Op("Butterworth filter", filt, [Param("kind", "Type", "Low-pass", ["Low-pass", "High-pass"]),
                                    Param("cutoff", "Cutoff frequency (1/X units)", 0.1, low=0), Param("order", "Order", 4, low=1, high=10)]),
    Op("Differentiate", derivative, [Param("order", "Order", 1, low=1, high=4)], overlay=False),
    Op("Integrate", integral, overlay=False),
    Op("Interpolate", interp, [Param("method", "Method", "Cubic spline", ["Cubic spline", "Linear", "Akima", "Monotone (PCHIP)"]),
                               Param("points", "Points", 500, low=2, high=1_000_000)]),
    Op("Normalize", normalize, [Param("method", "Method", "0 to 1", ["0 to 1", "Maximum = 1", "Z-score", "Area = 1"])], overlay=False),
    Op("FFT", fft, [Param("window", "Window", "None", ["None", "Hann", "Hamming", "Blackman"]),
                    Param("detrend", "Remove first", "Mean", ["Mean", "Linear trend", "Nothing"])], overlay=False),
    Op("Baseline (asymmetric least squares)", baseline, [Param("smoothness", "Smoothness (log10)", 5.0, low=0, high=12),
                                                         Param("asymmetry", "Asymmetry", 0.01, low=0.0001, high=0.5)]),
    Op("Find peaks", peaks, [Param("prominence", "Minimum prominence (% of range)", 5.0, low=0, high=100)], plot="scatter"),
]


# ---- statistics -----------------------------------------------------------------
def _groups(groups, minimum=2):
    out = []
    for name, v in groups:
        v = v[np.isfinite(v)]
        if len(v) < minimum:
            raise ValueError(f"{name} needs at least {minimum} numbers")
        out.append((name, v))
    return out


def describe(groups):
    out = [f"{'Column':<14}{'N':>7}{'Mean':>13}{'SD':>13}{'SEM':>13}{'Min':>13}{'Q1':>13}{'Median':>13}{'Q3':>13}{'Max':>13}"]
    for name, v in _groups(groups, 1):
        sd = v.std(ddof=1) if len(v) > 1 else np.nan
        q = np.percentile(v, [0, 25, 50, 75, 100])
        out.append(f"{name[:13]:<14}{len(v):>7}" + "".join(f"{a:>13.6g}" for a in [v.mean(), sd, sd / np.sqrt(len(v)), *q]))
    return "\n".join(out)


def _need(groups, n):
    if len(groups) != n:
        raise ValueError(f"Select exactly {n} column{'s' if n > 1 else ''}")


def ttest(groups):
    _need(groups, 2)
    (n1, a), (n2, b) = _groups(groups)
    r = stats.ttest_ind(a, b, equal_var=False)
    ci = r.confidence_interval()
    return (f"{n1} vs {n2}\nMean difference {a.mean() - b.mean():.6g}   95% CI [{ci.low:.6g}, {ci.high:.6g}]\n"
            f"t = {r.statistic:.5g}   df = {r.df:.5g}   p = {r.pvalue:.5g} (two-sided, Welch)")


def ttest_paired(groups):
    _need(groups, 2)
    (n1, a), (n2, b) = groups
    n = min(len(a), len(b))
    ok = np.isfinite(a[:n]) & np.isfinite(b[:n])
    a, b = a[:n][ok], b[:n][ok]
    if len(a) < 2:
        raise ValueError("At least 2 complete pairs are needed")
    r = stats.ttest_rel(a, b)
    ci = r.confidence_interval()
    return (f"{n1} vs {n2}, {len(a)} pairs\nMean difference {np.mean(a - b):.6g}   95% CI [{ci.low:.6g}, {ci.high:.6g}]\n"
            f"t = {r.statistic:.5g}   df = {r.df:.5g}   p = {r.pvalue:.5g} (two-sided)")


def mannwhitney(groups):
    _need(groups, 2)
    (n1, a), (n2, b) = _groups(groups)
    r = stats.mannwhitneyu(a, b, alternative="two-sided")
    return f"{n1} vs {n2}\nU = {r.statistic:.6g}   p = {r.pvalue:.5g} (two-sided)"


def anova(groups):
    if len(groups) < 2:
        raise ValueError("Select at least 2 columns")
    g = _groups(groups)
    vals = [v for _, v in g]
    everything = np.concatenate(vals)
    ssb = sum(len(v) * (v.mean() - everything.mean()) ** 2 for v in vals)
    ssw = sum(((v - v.mean()) ** 2).sum() for v in vals)
    d1, d2 = len(vals) - 1, len(everything) - len(vals)
    r = stats.f_oneway(*vals)
    out = [f"{'Source':<10}{'DF':>6}{'Sum sq':>14}{'Mean sq':>14}{'F':>12}{'p':>12}",
           f"{'Between':<10}{d1:>6}{ssb:>14.6g}{ssb / d1:>14.6g}{r.statistic:>12.5g}{r.pvalue:>12.4g}",
           f"{'Within':<10}{d2:>6}{ssw:>14.6g}{ssw / d2:>14.6g}", "",
           f"Levene test of equal variances: p = {stats.levene(*vals).pvalue:.4g}", "", "Tukey HSD, 95% confidence"]
    t = stats.tukey_hsd(*vals)
    ci = t.confidence_interval()
    for i in range(len(g)):
        for j in range(i + 1, len(g)):
            out.append(f"  {g[i][0]} - {g[j][0]}: {t.statistic[i, j]:.5g}  [{ci.low[i, j]:.5g}, {ci.high[i, j]:.5g}]  p = {t.pvalue[i, j]:.4g}")
    return "\n".join(out)


def kruskal(groups):
    if len(groups) < 2:
        raise ValueError("Select at least 2 columns")
    r = stats.kruskal(*[v for _, v in _groups(groups)])
    return f"H = {r.statistic:.6g}   df = {len(groups) - 1}   p = {r.pvalue:.5g}"


def correlation(groups):
    if len(groups) < 2:
        raise ValueError("Select at least 2 columns")
    out = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            (n1, a), (n2, b) = groups[i], groups[j]
            n = min(len(a), len(b))
            ok = np.isfinite(a[:n]) & np.isfinite(b[:n])
            if ok.sum() < 3:
                raise ValueError(f"{n1} and {n2} need at least 3 complete pairs")
            p, s = stats.pearsonr(a[:n][ok], b[:n][ok]), stats.spearmanr(a[:n][ok], b[:n][ok])
            out.append(f"{n1} vs {n2} (N = {ok.sum()}): Pearson r = {p.statistic:.6f}, p = {p.pvalue:.4g};  "
                       f"Spearman rho = {s.statistic:.6f}, p = {s.pvalue:.4g}")
    return "\n".join(out)


def normality(groups):
    out = []
    for name, v in _groups(groups, 3):
        r = stats.shapiro(v)
        out.append(f"{name}: N = {len(v)}, W = {r.statistic:.6f}, p = {r.pvalue:.5g}")
    return "\n".join(out)


STATS = {"Descriptive statistics": describe, "Correlation": correlation, "Normality test (Shapiro-Wilk)": normality, "-1": None,
         "Two-sample t-test": ttest, "Paired t-test": ttest_paired, "One-way ANOVA": anova, "-2": None,
         "Mann-Whitney test": mannwhitney, "Kruskal-Wallis test": kruskal}
