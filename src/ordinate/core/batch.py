"""Repeat everything done to one workbook on many data files."""
from __future__ import annotations

import os
import re

import numpy as np

from .importers import import_file
from .model import Project, Workbook, cell_text, new_id
from .operations import outputs
from .render import export


def roots(project: Project, book: Workbook) -> list:
    """Sheets that hold the original data: read by a recipe and written by none."""
    written = {sid for o in project.operations for sid, _ in o.outputs}
    read = {o.sheet_id for o in project.operations if o.kind != "global"}
    return [s for s in book.sheets if s.id in read and s.id not in written]


def recipes(project: Project, book: Workbook) -> list:
    here = {s.id for s in book.sheets}
    return [o for o in project.operations if o.sheet_id in here and o.kind != "global"]  # a global fit is about several data sets


def graphs(project: Project, book: Workbook) -> list:
    """Graphs that show only this workbook."""
    here = {s.id for s in book.sheets} - {sid for o in project.operations if o.kind == "global" for sid, _ in o.outputs}
    out = []
    for g in project.graphs:
        used = {p.sheet_id for la in g.layers for p in la.plots}
        if used and used <= here:
            out.append(g)
    return out


def _clone(project: Project, book: Workbook, with_graphs: bool) -> Project:
    """A new project with a copy of one workbook, its recipes and its graphs, all with new ids."""
    meta, arrays = project.snapshot()
    ops = {o.id for o in recipes(project, book)}
    shown = {g.id for g in graphs(project, book)} if with_graphs else set()
    part = {"books": [b for b in meta["books"] if b["id"] == book.id], "graphs": [g for g in meta["graphs"] if g["id"] in shown],
            "notes": [], "operations": [o | {"note_id": "", "stamp": "", "error": "", "auto": True} for o in meta["operations"] if o["id"] in ops]}
    old: set = set()

    def walk(v):
        if isinstance(v, dict):
            if isinstance(v.get("id"), str):
                old.add(v["id"])
            for w in v.values():
                walk(w)
        elif isinstance(v, list):
            for w in v:
                walk(w)
    walk(part)
    ids = {i: new_id() for i in old}

    def swap(v):
        if isinstance(v, dict):
            return {k: swap(w) for k, w in v.items()}
        if isinstance(v, (list, tuple)):
            return [swap(w) for w in v]
        return ids.get(v, v) if isinstance(v, str) else v
    part = swap(part)
    return Project.restore(part, {ids[i]: a for i, a in arrays.items() if i in ids})


def _fill(sheet, data) -> None:
    """Put a file's columns into a copy of the template sheet, by position."""
    plain = [c for c in sheet.columns if not c.formula and not c.owner]
    need = [c for c in plain if len(c.values)]
    if len(data.columns) < len(need):
        raise ValueError(f"the file has {len(data.columns)} columns, but {len(need)} are needed")
    for c in sheet.columns:
        c.masked = []
    for c, new in zip(plain, data.columns):
        c.values, c.date, c.date_order = new.values, new.date, new.date_order
    for c in plain[len(data.columns):]:
        c.values = c.values[:0]


def _free(path: str) -> str:
    """The path, or with a number if a file of that name exists."""
    root, ext = os.path.splitext(path)
    k = 2
    while os.path.exists(path):
        path, k = f"{root} {k}{ext}", k + 1
    return path


def _titles(ops) -> list[str]:
    """What to add to the column names of each recipe, needed only when there are several."""
    return [""] if len(ops) == 1 else [f" · {o.label} {o.name.lower()} {k}" for k, o in enumerate(ops, 1)]


def _collect(project: Project) -> tuple[dict, dict]:
    """({column: (role, value)}, {table: rows}) for one file."""
    row: dict = {}
    tables: dict = {}
    ops = [o for o in project.operations if o.kind != "analysis" or o.name == "Find peaks"]
    for o, tag in zip(ops, _titles(ops)):
        if o.error:
            continue
        if o.kind == "analysis":
            cols = [c for _, cs in outputs(project, o) for c in cs if c is not None]
            rows = [{c.long_name: float(c.values[i]) for c in cols} for i in range(min((len(c.values) for c in cols), default=0))]
            row["Number of peaks" + tag] = ("Y", len(rows))
            tables[tag.lstrip(" ·") or "Peaks"] = rows
            continue
        if o.kind == "peaks":
            row["Number of peaks" + tag] = ("Y", len(o.rows))
            for i, r in enumerate(o.rows[:8], 1):
                for n in ("Center", "FWHM", "Height", "Area"):
                    row[f"{n} {i}{tag}"] = ("Y", r[n])
                    row[f"{n} {i} error{tag}"] = ("yErr", r[f"{n} error"])
            if "r2" in o.summary:
                row["R-square" + tag] = ("Y", o.summary["r2"])
            tables[tag.lstrip(" ·") or "Peaks"] = [{"Peak": i, **r} for i, r in enumerate(o.rows, 1)]
        elif o.kind == "fit":
            s = o.summary
            for n, v, e in zip(s["params"], s["values"], s["errors"]):
                row[n + tag] = ("Y", v)
                row[n + " error" + tag] = ("yErr", e)
            for n, v in s["derived"].items():
                row[n + tag] = ("Y", v)
            row["R-square" + tag] = ("Y", s["r2"])
        elif o.kind == "measure" and o.name != "Find peaks":
            for n, v in o.rows[0].items():
                if n not in ("From", "To"):
                    row[n + tag] = ("Y", v)
        elif o.kind == "measure":
            row["Number of peaks" + tag] = ("Y", len(o.rows))
            tables[tag.lstrip(" ·") or "Peaks"] = o.rows
    return row, tables


def run(project: Project, book_id: str, paths: list[str], keep=True, with_graphs=True, export_to: str | None = None, ext="pdf",
        progress=lambda done, name: True):
    """Process each file. Returns (results workbook or None, [(file, problem), ...]). progress returns False to stop."""
    book = project.item(book_id)
    ops = recipes(project, book)
    if not ops:
        raise ValueError("Fit or analyze this data first. Batch processing then repeats it on your other files.")
    src = roots(project, book)
    names = [s.name for s in src]
    lines, problems, tables = [], [], {}
    for k, path in enumerate(paths):
        if not progress(k, os.path.basename(path)):
            break
        stem = os.path.splitext(os.path.basename(path))[0]
        fails, row = [], {}
        try:
            sheets = import_file(path)
            temp = _clone(project, book, bool(with_graphs and keep) or bool(export_to))
            copy = temp.books[0]
            for n, s in enumerate(roots(temp, copy)):
                data = sheets[0] if len(src) == 1 else next((d for d in sheets if d.name == names[n]), None)
                if data is None:
                    raise ValueError(f"the file has no sheet named {names[n]}")
                _fill(s, data)
            for o in temp.operations:  # a result left over from the template must never pass for this file's
                o.error, o.summary, o.rows = "", {}, []
                for sid, cids in o.outputs:
                    for c in temp.sheet(sid).columns if temp.sheet(sid) else []:
                        if c.owner:
                            c.values = np.array([], dtype=float)
            temp.recalculate()
            fails = [f"{o.label} {o.name.lower()}: {o.error}" for o in temp.operations if o.error]
            fails += [f"column {c.name} of {s.name}: {c.error}" for s in copy.sheets for c in s.columns if c.error and c.formula]
            row, extra = _collect(temp)
            for t, rows in extra.items():
                tables.setdefault(t, []).extend({"File": stem, **r} for r in rows)
            if export_to:
                for g in temp.graphs:
                    export(g, temp, _free(os.path.join(export_to, f"{stem} - {re.sub(r'[/:]', '_', g.name)}.{ext}")))
            if keep:
                used = {x.name for x in project.items}
                copy.name = stem if stem not in used else project._name(stem + " ")
                project.books.append(copy)
                project.operations += temp.operations
                if with_graphs:
                    for g in temp.graphs:
                        want = f"{stem} {g.name}"
                        g.name = want if want not in {x.name for x in project.items} else project._name(want + " ")
                        project.graphs.append(g)
        except Exception as exc:  # one bad file must not stop the rest
            fails.append(str(exc) or type(exc).__name__)
        lines.append((stem, row, "; ".join(fails)))
        if fails:
            problems.append((os.path.basename(path), "; ".join(fails)))
    if not lines:
        return None, problems
    out = project.new_book("Batch results", empty=True)
    s = out.sheets[0]
    s.name = "Summary"
    s.add([ln[0] for ln in lines], "X", "File")
    cols: dict = {}
    for _, row, _ in lines:
        for n, (role, _) in row.items():
            cols.setdefault(n, role)
    for n, role in cols.items():
        s.add([cell_text(float(row[n][1])) if n in row else "" for _, row, _ in lines], role, n)
    if problems:
        s.add([ln[2] for ln in lines], "None", "Problem")
    for t, rows in tables.items():
        q = out.add_sheet(t)
        for n in dict.fromkeys(k for r in rows for k in r):
            q.add([v if isinstance(v := r.get(n, ""), str) else cell_text(float(v)) for r in rows], "None", n)
    return out, problems
