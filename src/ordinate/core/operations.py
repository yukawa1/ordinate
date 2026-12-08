"""Live results: every fit and analysis is stored as a recipe and repeated when its data changes."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from . import analysis, fitting, globalfit, peaks, region
from .model import Column, Operation, Project, Sheet, cell_text, to_array

MEASURES = {"Integrate": "Integrals", "Statistics": "Region statistics", "Find peaks": "Region peaks"}


# -- input --------------------------------------------------------------------------
def inputs(project: Project, op: Operation):
    """(x, y, errors or None) without masked points. A global fit: the same for each data set, in one long list."""
    if op.kind == "global":
        return [a for one in op.params["sets"] for a in curve(project, *one[:4])]
    return curve(project, op.sheet_id, op.x_id, op.y_id, op.err_id)


def curve(project: Project, sheet_id, x_id, y_id, err_id):
    s = project.sheet(sheet_id)
    y = s.column(y_id) if s else None
    x = s.column(x_id) if s and x_id else None
    if y is None or (x_id and x is None):
        raise ValueError("the source data was deleted")
    if x is not None and x.is_text:
        raise ValueError("the X column contains text")
    yv = y.usable()
    e = s.column(err_id) if err_id else None
    return (x.usable() if x else np.arange(1, len(yv) + 1, dtype=float)), yv, e.numbers() if e else None


def stamp(op: Operation, data) -> str:
    """Changes whenever the result could change. Fit start values are left out: each fit updates them itself."""
    h = hashlib.blake2b(digest_size=12)
    for a in data:
        h.update(b"-" if a is None else np.ascontiguousarray(a).tobytes() + b"|")
    h.update(json.dumps({k: v for k, v in op.params.items() if k != "values"}, sort_keys=True).encode())
    return h.hexdigest()


def outputs(project: Project, op: Operation) -> list[tuple[Sheet, list[Column | None]]]:
    out = []
    for sid, cids in op.outputs:
        s = project.sheet(sid)
        if s is not None and (not cids or any(s.column(c) for c in cids)):
            out.append((s, [s.column(c) for c in cids]))
    return out


def _own(c: Column, op: Operation, x: Column | None) -> None:
    c.owner = op.id
    if x is not None:
        c.date, c.date_order = x.date, x.date_order


# -- fits ---------------------------------------------------------------------------
def build_model(p: dict) -> fitting.Model:
    kind = p["kind"]
    if kind in fitting.MODELS:
        return fitting.MODELS[kind]
    if kind.startswith("Multiple peaks: "):
        return fitting.multipeak(kind.split(": ")[1], int(p.get("npeaks", 2)))
    return fitting.custom(p["expr"])


def run_fit(p: dict, x, y, err) -> fitting.FitResult:
    m = build_model(p)
    n = min([len(x), len(y)] + ([len(err)] if err is not None else []))
    x, y = x[:n], y[:n]
    ok = np.isfinite(x) & np.isfinite(y)
    if p.get("lo") is not None:
        ok &= x >= p["lo"]
    if p.get("hi") is not None:
        ok &= x <= p["hi"]
    x, y = x[ok], y[ok]
    sigma = err[:n][ok] if err is not None and p.get("use_err") else None
    k = len(m.params)
    if not len(x):
        raise ValueError("no data in the X range of the fit")
    values = np.array(p["values"], float)
    fixed = np.array(p.get("fixed") or [False] * k, bool)
    lo, hi = (np.array([d if v is None else v for v in (p.get(key) or [None] * k)], float)
              for key, d in (("lower", -np.inf), ("upper", np.inf)))
    starts = [values]
    if m.name != "Custom":  # new data may need new start values
        try:
            with np.errstate(all="ignore"):
                g = np.array(m.guess(x, y), float)
            if len(g) == k and np.isfinite(g).all():
                starts.append(np.where(fixed, values, g))
        except Exception:
            pass
    best, problem = None, None
    for s in starts:
        try:
            r = fitting.fit(m, x, y, s, fixed, lo, hi, sigma, bool(p.get("abs_err")), p.get("robust") or "")
            if best is None or r.objective < best.objective:
                best = r
        except (ValueError, np.linalg.LinAlgError) as exc:
            problem = problem or exc
    if best is None:
        raise problem
    return best


def region_fit_params(r: fitting.FitResult, lo, hi, use_err) -> dict:
    return {"kind": r.model.name, "values": r.values.tolist(), "lo": lo, "hi": hi, "use_err": use_err}


def write_fit(project: Project, op: Operation, r: fitting.FitResult) -> None:
    op.params = {**op.params, "values": r.values.tolist()}
    grid = np.linspace(r.x.min(), r.x.max(), 1000)
    with np.errstate(all="ignore"):
        f, (c, p), fv = r.predict(grid), r.bands(grid), r.predict(r.x)
    tables = [[to_array(list(r.model.params)), r.values, r.errors], [grid, f, f - c, f + c, f - p, f + p], [r.x, r.y, fv, r.y - fv]]
    for (sid, cids), table in zip(op.outputs, tables):
        s = project.sheet(sid)
        for cid, vals in zip(cids, table):
            col = s.column(cid) if s else None
            if col is not None:
                col.values = np.array(vals)
                if table is tables[0] and vals is r.values:
                    col.comments = r.model.name
    op.summary = {"params": list(r.model.params), "values": r.values.tolist(), "errors": r.errors.tolist(), "r2": float(r.r2),
                  "derived": {k: float(v) for k, v in r.model.derived(dict(zip(r.model.params, r.values))).items()} if r.model.derived else {}}
    note = project.item(op.note_id) if op.note_id else None
    if note is not None:
        note.text = r.report(op.label)


def add_fit(project: Project, r, params, sheet, x, y, err=None) -> Operation:
    book = project.book_of(sheet.id)
    xl, xu = (x.label, x.units) if x else ("Row", "")
    op = Operation("fit", "Curve fit", dict(params), sheet.id, x.id if x else None, y.id, err.id if err else None, y.label)
    for name, cols in (("Fit parameters", (("X", "Parameter", ""), ("Y", "Value", ""), ("yErr", "Standard error", ""))),
                       ("Fit curve", (("X", xl, xu), *(("Y", n, y.units) for n in (
                           "Fit", "95% confidence low", "95% confidence high", "95% prediction low", "95% prediction high")))),
                       ("Residuals", (("X", xl, xu), ("Y", y.label, y.units), ("Y", "Fitted", y.units), ("Y", "Residual", y.units)))):
        s = book.add_sheet(f"{name} {y.label}")
        for role, long, units in cols:
            _own(s.add((), role, long, units), op, x if long == xl and role == "X" else None)
        op.outputs.append([s.id, [c.id for c in s.columns]])
    op.note_id = project.new_note("", "Fit").id
    write_fit(project, op, r)
    op.stamp = stamp(op, inputs(project, op))
    project.operations.append(op)
    return op


# -- global fits --------------------------------------------------------------------
def run_global(p: dict, data) -> globalfit.GlobalResult:
    sets = []
    for x, y, err in zip(data[::3], data[1::3], data[2::3]):
        n = min(len(x), len(y))
        x, y = x[:n], y[:n]
        ok = np.ones(n, bool)
        if p.get("lo") is not None:
            ok &= x >= p["lo"]
        if p.get("hi") is not None:
            ok &= x <= p["hi"]
        if err is not None and p.get("use_err"):
            err = np.concatenate([err[:n], np.full(max(0, n - len(err)), np.nan)])[ok]
        else:
            err = None
        sets.append((x[ok], y[ok], err))
    limits = [None if p.get(key) is None else [d if v is None else v for v in p[key]] for key, d in (("lower", -np.inf), ("upper", np.inf))]
    return globalfit.fit(build_model(p), sets, [one[4] for one in p["sets"]], p["shared"], p.get("start"), p.get("fixed"), *limits,
                         bool(p.get("abs_err")), p.get("values"))


def write_global(project: Project, op: Operation, r: globalfit.GlobalResult) -> None:
    op.params = {**op.params, "values": r.whole.values.tolist()}
    (sid, ids), (cid, curves) = op.outputs
    s, names = project.sheet(sid), r.model.params
    ids = list(ids)
    if s is not None:
        while len(ids) < 1 + 2 * len(names):      # another function can have more parameters
            c = s.add((), "yErr" if len(ids) % 2 == 0 else "Y")
            c.owner = op.id
            ids.append(c.id)
        op.outputs = [[sid, ids], [cid, curves]]
        table = [("Data set", to_array(list(r.labels)))]
        for j, name in enumerate(names):
            table += [(name, np.array([p.values[j] for p in r.parts])), (f"{name} error", np.array([p.errors[j] for p in r.parts]))]
        table += [("", np.array([], float))] * (len(ids) - len(table))
        for i, (name, vals) in zip(ids, table):
            c = s.column(i)
            if c is not None:
                c.long_name, c.values = name, vals
    s = project.sheet(cid)
    for k, p in enumerate(r.parts):
        grid = np.linspace(p.x.min(), p.x.max(), 500)
        with np.errstate(all="ignore"):
            both = grid, p.predict(grid)
        for i, vals in zip(curves[2 * k:2 * k + 2], both):
            c = s.column(i) if s else None
            if c is not None:
                c.values = vals
    op.summary = {"r2": float(r.whole.r2)}
    note = project.item(op.note_id) if op.note_id else None
    if note is not None:
        note.text = r.report()


def add_global(project: Project, r: globalfit.GlobalResult, params: dict) -> Operation:
    first = params["sets"][0]
    book = project.book_of(first[0])
    op = Operation("global", "Global fit", dict(params), first[0], first[1], first[2], first[3], f"{len(r.labels)} data sets")
    s = book.add_sheet("Global fit parameters")
    s.add((), "X").owner = op.id
    c = book.add_sheet("Global fit curves")
    for sid, x_id, y_id, _, label in params["sets"]:
        src = project.sheet(sid)
        x, y = src.column(x_id) if x_id else None, src.column(y_id)
        _own(c.add((), "X", x.label if x else "Row", x.units if x else ""), op, x)
        _own(c.add((), "Y", f"Fit {label}", y.units), op, None)
    op.outputs = [[s.id, [s.columns[0].id]], [c.id, [q.id for q in c.columns]]]
    op.note_id = project.new_note("", "Global fit").id
    write_global(project, op, r)
    op.stamp = stamp(op, inputs(project, op))
    project.operations.append(op)
    return op


# -- analysis -----------------------------------------------------------------------
def _op(name) -> analysis.Op:
    return next(o for o in analysis.OPS if o.name == name)


def add_analysis(project: Project, name: str, params: dict, sheet, x, y) -> Operation:
    op = Operation("analysis", name, dict(params), sheet.id, x.id if x else None, y.id, None, y.label)
    data = inputs(project, op)
    cols = _op(name).run(*data[:2], **params)
    out = project.book_of(sheet.id).add_sheet(f"{name.split(' (')[0]} {y.label}")
    for col, role, vals in cols:
        same_x = col == "X" and x is not None
        _own(out.add(vals, role, x.label if same_x else col, x.units if same_x else ""), op, x if same_x else None)
    if _op(name).overlay:
        out.columns[1].units = y.units
    op.outputs = [[out.id, [c.id for c in out.columns]]]
    _comment(out.columns, op)
    op.stamp = stamp(op, data)
    project.operations.append(op)
    return op


def _comment(cols, op):
    if len(cols) > 1 and cols[1] is not None:
        cols[1].comments = ", ".join(f"{a}={b}" for a, b in op.params.items())


# -- measurements: rows of a shared table -------------------------------------------
def _measure(op, x, y) -> list[dict]:
    p = op.params
    lo, hi = p["lo"], p["hi"]
    if op.name == "Integrate":
        rows = [region.integrate(x, y, lo, hi, p.get("option") or region.BASELINES[0])[0]]
    elif op.name == "Statistics":
        rows = [region.statistics(x, y, lo, hi)]
    else:
        rows = region.peaks(x, y, lo, hi)
    return [{"From": lo, "To": hi, **r} for r in rows]


def _fill_table(project: Project, sid: str) -> None:
    """Rewrite a table of measurements from all the recipes that feed it."""
    s = project.sheet(sid)
    feed = [o for o in project.operations if o.kind == "measure" and o.outputs[0][0] == sid]
    rows = [{"Graph": o.params.get("graph", ""), "Curve": o.label, **r} for o in feed for r in o.rows]
    owned = {c.long_name: c for c in s.columns if c.owner}
    for name in dict.fromkeys(k for r in rows for k in r):
        if name not in owned:
            owned[name] = s.add(role="None", long_name=name)
            owned[name].owner = feed[0].id
    for name, c in owned.items():
        c.values = to_array([v if isinstance(v := r.get(name, ""), str) else cell_text(float(v)) for r in rows])


def add_measure(project: Project, mode: str, params: dict, sheet, x, y) -> tuple[Operation, Sheet]:
    book = project.book_of(sheet.id)
    op = Operation("measure", mode, dict(params), sheet.id, x.id if x else None, y.id, None, y.label)
    data = inputs(project, op)
    op.rows = _measure(op, *data[:2])
    here = {s.id for s in book.sheets}
    sid = next((o.outputs[0][0] for o in project.operations if o.kind == "measure" and o.name == mode and o.outputs[0][0] in here), None)
    out = project.sheet(sid) if sid else book.add_sheet(MEASURES[mode])
    op.outputs = [[out.id, []]]
    op.stamp = stamp(op, data)
    project.operations.append(op)
    _fill_table(project, out.id)
    return op, out


# -- peak analyzer ------------------------------------------------------------------
def write_peaks(project: Project, op: Operation, r: peaks.Result) -> None:
    """Fill the three result sheets. New data can have more peaks, so curve columns are added as needed."""
    n = len(r.curves)
    out = [[sid, list(cids)] for sid, cids in op.outputs]
    s = project.sheet(out[1][0])
    for i in range(len(out[1][1]) - 3, n):
        if s is not None:
            c = s.add((), "Y", f"Peak {i + 1}", s.columns[1].units)
            c.owner = op.id
            out[1][1].append(c.id)
    op.outputs = out
    blank = np.array([], dtype=float)
    extra = max(0, len(out[1][1]) - 3 - n)
    tables = [[np.arange(1, n + 1, dtype=float), *(np.array([row[k] for row in r.rows], float) for k in peaks.COLUMNS)],
              [r.grid, r.grid_base, r.total if r.fit else blank, *r.curves, *([blank] * extra)],
              [r.x, r.y, r.base, r.y - r.base, r.y - r.fitted if r.fit else blank]]
    for (sid, cids), table in zip(out, tables):
        s = project.sheet(sid)
        for cid, vals in zip(cids, table):
            col = s.column(cid) if s else None
            if col is not None:
                col.values = np.array(vals, float)
    op.rows = r.rows
    op.summary = {"r2": float(r.fit.r2)} if r.fit else {}


def add_peaks(project: Project, r: peaks.Result, params: dict, sheet, x, y, err=None) -> Operation:
    book = project.book_of(sheet.id)
    xl, xu = (x.label, x.units) if x else ("Row", "")
    op = Operation("peaks", "Peak Analyzer", dict(params), sheet.id, x.id if x else None, y.id, err.id if err else None, y.label)
    role = lambda k: "yErr" if k.endswith("error") else "Y"
    unit = {"Center": xu, "FWHM": xu, "Height": y.units, "Equivalent width": xu}
    for name, cols in (("Peaks", [("X", "Peak", ""), *((role(k), k, unit.get(k.removesuffix(" error"), "")) for k in peaks.COLUMNS)]),
                       ("Peak curves", [("X", xl, xu), ("Y", "Baseline", y.units), ("Y", "Fit", y.units)]),
                       ("Peak data", [("X", xl, xu), *(("Y", k, y.units) for k in (y.label, "Baseline", "Without baseline", "Residual"))])):
        s = book.add_sheet(f"{name} {y.label}")
        for ro, long, units in cols:
            _own(s.add((), ro, long, units), op, x if long == xl and ro == "X" else None)
        op.outputs.append([s.id, [c.id for c in s.columns]])
    write_peaks(project, op, r)
    op.stamp = stamp(op, inputs(project, op))
    project.operations.append(op)
    return op


# -- keeping up to date -------------------------------------------------------------
def run(project: Project, op: Operation, data) -> None:
    if op.kind == "global":
        return write_global(project, op, run_global(op.params, data))
    x, y, err = data
    if op.kind == "fit":
        write_fit(project, op, run_fit(op.params, x, y, err))
    elif op.kind == "analysis":
        cols = outputs(project, op)[0][1]
        for col, (_, _, vals) in zip(cols, _op(op.name).run(x, y, **op.params)):
            if col is not None:
                col.values = to_array(vals)
        _comment(cols, op)
    elif op.kind == "peaks":
        write_peaks(project, op, peaks.analyze(op.params, x, y, err))
    else:
        op.rows = _measure(op, x, y)
        _fill_table(project, op.outputs[0][0])


def refresh(project: Project, force=()) -> None:
    """Repeat what is out of date, in the order the recipes were made, so that chains work."""
    project.operations[:] = [o for o in project.operations if outputs(project, o)]
    late = set()
    for op in project.operations:
        try:
            data = inputs(project, op)
        except ValueError as exc:
            op.error, op.stamp = str(exc), ""  # so that it runs again once the data is back
            continue
        now = stamp(op, data)
        if now == op.stamp and op.id not in force:
            continue
        if not op.auto and op.id not in force:
            late.add(op.id)
            continue
        try:
            run(project, op, data)
            op.error = ""
        except Exception as exc:  # shown on the result's columns; the old result stays
            op.error = str(exc) or type(exc).__name__
            if op.kind == "measure":
                op.rows = [{"From": op.params["lo"], "To": op.params["hi"]}]
                _fill_table(project, op.outputs[0][0])
        op.stamp = now
        for s, _ in outputs(project, op):
            s.recalculate()
    for op in project.operations:
        text = f"Not updated: {op.error}" if op.error else "Out of date: choose Analysis > Recalculate Now" if op.id in late else ""
        if text:
            for s, cols in outputs(project, op):
                for c in cols or [c for c in s.columns if c.owner]:
                    if c is not None:
                        c.error = text


def find(project: Project, sheet_id: str) -> list[Operation]:
    """Recipes that write to a sheet; failing that, those that read it."""
    return ([o for o in project.operations if any(sid == sheet_id for sid, _ in o.outputs)]
            or [o for o in project.operations if o.sheet_id == sheet_id])


def unlink(project: Project, op: Operation) -> None:
    """Make a result ordinary editable data."""
    gone = [op]
    if op.kind == "measure":  # one table, so all its rows
        gone = [o for o in project.operations if o.kind == "measure" and o.outputs == op.outputs]
    ids = {o.id for o in gone}
    project.operations[:] = [o for o in project.operations if o.id not in ids]
    for b in project.books:
        for s in b.sheets:
            for c in s.columns:
                if c.owner in ids:
                    c.owner = c.error = ""
