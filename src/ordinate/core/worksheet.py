"""Tools that make a new sheet out of others. Filtered rows are left out."""
from __future__ import annotations

import re

import numpy as np

from .model import Column, Sheet, Workbook, cell_text, parse_number, to_array


def rows(sheet: Sheet) -> np.ndarray:
    """The rows that the sheet's filter lets through."""
    n = sheet.nrows
    hidden = next((c.hidden_array(n) for c in sheet.columns if c.hidden is not None), np.zeros(n, dtype=bool))
    return np.flatnonzero(~hidden)


def take(c: Column, idx) -> np.ndarray:
    """Values in these rows; -1 or a row past the end gives a blank."""
    idx = np.asarray(idx, dtype=int)
    ok = (idx >= 0) & (idx < len(c.values))
    if c.is_text:
        return to_array([str(c.values[i]) if k else "" for i, k in zip(idx, ok)])
    out = np.full(len(idx), np.nan)
    out[ok] = c.values[idx[ok]]
    return out


def texts(c: Column | None, idx) -> list[str]:
    return [c.text(int(i)) if c is not None else "" for i in idx]


def _like(new: Column, c: Column | None) -> Column:
    """A copy of dates is dates too."""
    if c is not None and c.date and not new.is_text:
        new.date, new.date_order = c.date, c.date_order
    return new


def transpose(book: Workbook, sheet: Sheet) -> Sheet:
    """Rows become columns. The first X column gives the names of the new ones."""
    head = next((c for c in sheet.columns if c.role == "X"), None)
    body = [c for c in sheet.columns if c is not head]
    idx = rows(sheet)
    if not len(idx) or not body:
        raise ValueError("There is no data to transpose")
    if len(idx) > 2000:
        raise ValueError(f"This sheet has {len(idx)} rows. Only up to 2000 rows can become columns.")
    out = book.add_sheet(f"{sheet.name} transposed")
    names = to_array([c.label for c in body])
    out.add(names, "Label" if names.dtype.kind == "U" else "X", head.label if head else "")
    data = [texts(c, idx) for c in body]
    titles = [head.text(int(i), False) for i in idx] if head else [""] * len(idx)
    for k, t in enumerate(titles):
        out.add([d[k] for d in data], "Y", t)
    return out


def stack(book: Workbook, sheet: Sheet, cols: list[Column]) -> Sheet:
    """Columns one below the other, with their names beside them. If the names are numbers the result is XYZ data."""
    if len(cols) < 2:
        raise ValueError("Select at least two Y columns to stack")
    x = sheet.x_for(cols[0])
    idx = rows(sheet)
    out = book.add_sheet(f"{sheet.name} stacked")
    names = to_array([c.label for c in cols])
    numeric = names.dtype.kind != "U" and np.isfinite(names).all()
    xs = take(x, idx) if x else idx + 1.0
    _like(out.add(np.tile(xs, len(cols)) if xs.dtype.kind != "U" else [str(v) for v in xs] * len(cols), "X", x.label if x else "Row",
                  x.units if x else ""), x)
    out.add(np.repeat(names, len(idx)) if numeric else [str(v) for v in names for _ in idx], "Y" if numeric else "Label", "Column")
    parts = [take(c, idx) for c in cols]
    value = np.concatenate(parts) if all(p.dtype.kind != "U" for p in parts) else [cell_text(v) for p in parts for v in p]
    out.add(value, "Z" if numeric else "Y", "Value", cols[0].units if len({c.units for c in cols}) == 1 else "")
    return out


def append(book: Workbook, first: Sheet, second: Sheet) -> Sheet:
    """Rows of both sheets. Columns with the same long name go together, otherwise by position."""
    a, b = rows(first), rows(second)
    left = list(second.columns)
    out = book.add_sheet(f"{first.name} + {second.name}")
    pairs = []
    for c in first.columns:
        m = next((d for d in left if c.long_name and d.long_name == c.long_name), None)
        if m is not None:
            left.remove(m)
        pairs.append([c, m])
    free = [d for d in left if not d.long_name or d.long_name not in {c.long_name for c in first.columns}]
    by_place = {i: d for i, d in enumerate(second.columns) if d in free}
    for i, pair in enumerate(pairs):
        d = by_place.get(i)
        if pair[1] is None and d is not None and not (pair[0].long_name and d.long_name):
            pair[1] = d
            left.remove(d)
    for c, d in pairs + [[None, d] for d in left]:
        src = c or d
        parts = [take(q, i) if q else np.full(len(i), np.nan) for q, i in ((c, a), (d, b))]
        same = {q.date for q in (c, d) if q is not None and len(q.values)}
        text = any(p.dtype.kind == "U" for p in parts) or len(same) > 1
        _like(out.add(texts(c, a) + texts(d, b) if text else np.concatenate(parts), src.role, src.long_name, src.units, src.comments), src)
    return out


def join(book: Workbook, first: Sheet, second: Sheet, key1: Column, key2: Column, keep: str) -> Sheet:
    """Rows of both sheets with the same key, side by side. keep: "left", "both" (only matches) or "all"."""
    a, b = rows(first), rows(second)

    def keys(c, idx):
        return [t.strip() for t in texts(c, idx)]
    where: dict = {}
    for i, k in zip(b, keys(key2, b)):
        if k:
            where.setdefault(k, []).append(int(i))
    left, right, used = [], [], set()
    for i, k in zip(a, keys(key1, a)):
        hits = where.get(k, []) if k else []
        used.update(hits)
        if hits or keep != "both":
            left += [int(i)] * max(1, len(hits))
            right += hits or [-1]
        if len(left) > 2_000_000:
            raise ValueError("The keys repeat so often that the result would have over 2 million rows")
    if keep == "all":
        extra = [int(i) for i in b if int(i) not in used]
        left += [-1] * len(extra)
        right += extra
    if not left:
        raise ValueError("No rows match")
    out = book.add_sheet(f"{first.name} + {second.name}")
    for c in first.columns:
        v = take(c, left)
        if c is key1 and -1 in left:
            v = [p if i >= 0 else q for i, p, q in zip(left, texts(key1, left), texts(key2, right))]
            if key1.date and key2.date:
                v = np.where(np.array(left) >= 0, take(key1, left), take(key2, right))
        _like(out.add(v, c.role, c.long_name, c.units, c.comments), c)
    for c in second.columns:
        if c is not key2:
            _like(out.add(take(c, right), "Y" if c.role == "X" else c.role, c.long_name or c.name, c.units, c.comments), c)
    return out


def find(sheet: Sheet, what: str, cols: list[Column], whole=False, case=False) -> list[tuple[Column, list[int]]]:
    """Cells that contain a text, or equal it. Numbers are found however they are written: 1e3 finds 1000."""
    out = []
    key = what if case else what.lower()
    num = parse_number(what) if what.strip() else None
    for c in cols:
        idx = rows(sheet)
        idx = idx[idx < len(c.values)]
        if whole and not c.is_text and not c.date and num is not None and np.isfinite(num):
            hit = idx[c.values[idx] == num].tolist()
        else:
            shown = ((int(i), c.text(int(i))) for i in idx)
            hit = [i for i, t in shown if ((t if case else t.lower()) == key if whole else key != "" and key in (t if case else t.lower()))]
        if hit:
            out.append((c, hit))
    return out


def replaced(text: str, what: str, new: str, whole=False, case=False) -> str:
    return new if whole else re.sub(re.escape(what), lambda _: new, text, flags=0 if case else re.IGNORECASE)
