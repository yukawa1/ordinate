"""Import CSV, text and Excel files into sheets."""
from __future__ import annotations

import csv
import os
import re
from collections import Counter

import numpy as np

from . import dates
from .model import Sheet, parse_number

_DECIMAL_COMMA = re.compile(r"^\s*[-+]?\d+,\d+([eE][-+]?\d+)?\s*$")


def _read(path: str) -> str:
    raw = open(path, "rb").read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _split(lines: list[str], delim: str | None) -> list[list[str]]:
    if delim is None:
        return [ln.split() for ln in lines]
    return [[t.strip() for t in row] for row in csv.reader(lines, delimiter=delim)]


def _sniff(lines: list[str]) -> str | None:
    best, score = None, (0.0, 0)
    for d in ("\t", ";", ",", "|", None):
        counts = Counter(len(r) for r in _split(lines[:200], d))
        width, hits = max(counts.items(), key=lambda kv: (kv[1], kv[0]))
        s = (round(hits / sum(counts.values()), 1), min(width, 2))
        if width > 1 and s > score:
            best, score = d, s
    return best if score[0] else ","


def _is_data(row: list[str]) -> bool:
    filled = [t for t in row if t]
    return bool(filled) and sum(parse_number(t) is not None or dates.looks(t) or dates.parse_time(t) is not None for t in filled) * 2 >= len(filled)


def parse_text(text: str) -> Sheet:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    comments = [ln.lstrip("#% ").rstrip() for ln in lines if ln.lstrip()[:1] in "#%"]
    body = [ln for ln in lines if ln.lstrip()[:1] not in "#%"]
    if not body:
        raise ValueError("The file contains no data")
    delim = _sniff(body)
    rows = _split(body, delim)
    if delim != ",":
        sample = [t for r in rows[:50] for t in r]
        if any(_DECIMAL_COMMA.match(t) for t in sample):
            rows = [[t.replace(",", ".") if _DECIMAL_COMMA.match(t) else t for t in r] for r in rows]
    sheet = rows_to_sheet(rows)
    if delim is None:
        _join_times(sheet)
    if comments and not any(c.long_name for c in sheet.columns):
        head = _split([comments[-1]], delim)[0]
        if len(head) == len(sheet.columns):
            for c, h in zip(sheet.columns, head):
                c.long_name = h
    return sheet


def rows_to_sheet(rows: list[list], name="Sheet1") -> Sheet:
    rows = [["" if t is None else str(t) for t in r] for r in rows]
    rows = [r for r in rows if any(t.strip() for t in r)]
    if not rows:
        raise ValueError("The file contains no data")
    width = Counter(len(r) for r in rows).most_common(1)[0][0]
    first = next((i for i, r in enumerate(rows) if len(r) == width and _is_data(r)), 1)
    head = [r for r in rows[:first] if len(r) == width][-3:]
    # A row with several text fields may still be data: only count leading rows as header.
    if len(head) > 1 and not any(_is_data(r) for r in rows):
        head = head[:1]
    data = rows[first:]
    width = max([width, *(len(r) for r in data)])
    sheet = Sheet(name)
    for j in range(width):
        meta = [r[j].strip() if j < len(r) else "" for r in head] + ["", "", ""]
        sheet.add([r[j] if j < len(r) else "" for r in data], "X" if j == 0 else "Y",
                  long_name=meta[0], units=meta[1], comments=meta[2])
    for c in sheet.columns:
        found = dates.detect(c.values) if c.is_text else None
        if found:
            c.values, c.date_order = found
            c.date = "date"
    return sheet


def _join_times(sheet: Sheet) -> None:
    """Text files with spaces split "2026-12-08 14:30" in two: put it together again."""
    for a, b in zip(sheet.columns, sheet.columns[1:]):
        if a.date == "date" and b.is_text and np.array_equal(a.values, np.floor(a.values), equal_nan=True):
            t = [dates.parse_time(v) for v in b.values]
            if len(t) == len(a.values) and all(v is not None for v in t):
                a.values = a.values + np.array(t)
                sheet.columns.remove(b)
                for i, c in enumerate(sheet.columns):
                    c.name = chr(65 + i) if i < 26 else c.name
                return


def import_file(path: str) -> list[Sheet]:
    if os.path.splitext(path)[1].lower() in (".xlsx", ".xlsm"):
        import openpyxl

        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        out = []
        for ws in wb.worksheets:
            rows = [list(r) for r in ws.iter_rows(values_only=True)]
            if any(v is not None for r in rows for v in r):
                out.append(rows_to_sheet(rows, ws.title))
        wb.close()
        if not out:
            raise ValueError("The workbook is empty")
        return out
    return [parse_text(_read(path))]


def export_csv(sheet: Sheet, path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([c.label for c in sheet.columns])
        if any(c.units for c in sheet.columns):
            w.writerow([c.units for c in sheet.columns])
        for r in range(sheet.nrows):
            w.writerow([c.text(r) for c in sheet.columns])
