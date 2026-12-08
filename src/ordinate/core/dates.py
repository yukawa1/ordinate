"""Dates and times. A date column holds days since 1 January 1970, matplotlib's unit, so every calculation just works."""
from __future__ import annotations

import re
from datetime import datetime, timedelta

import numpy as np

EPOCH = datetime(1970, 1, 1)
_MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
_TIME = r"(\d{1,2}):(\d{2})(?::(\d{2}(?:[.,]\d+)?))?\s*([ap]m)?"
_ZONE = r"(?:\s*(?:z|utc|[+-]\d{2}:?\d{2}))?"
_AFTER = rf"(?:(?:t|,?\s+)({_TIME}){_ZONE})?\.?"
_YMD = re.compile(rf"(\d{{4}})([-/.])(\d{{1,2}})\2(\d{{1,2}}){_AFTER}", re.I)
_NUM = re.compile(rf"(\d{{1,2}})([-/.])\s?(\d{{1,2}})\2\s?(\d{{4}}){_AFTER}", re.I)
_DMY = re.compile(rf"(\d{{1,2}})[-. ]+([a-z]{{3,9}})[-., ]+(\d{{4}}){_AFTER}", re.I)
_MDY = re.compile(rf"([a-z]{{3,9}})\.? (\d{{1,2}}),? (\d{{4}}){_AFTER}", re.I)
_CLOCK = re.compile(_TIME, re.I)
CONVERSIONS = {"auto": "Automatic", "dmy": "Day / month / year", "mdy": "Month / day / year", "time": "Time of day (hh:mm:ss)",
               "excel": "Excel day number", "unix": "Unix time (seconds)", "jd": "Julian date", "mjd": "Modified Julian date",
               "": "Not a date: show plain numbers"}
_FROM_NUMBER = {"excel": lambda v: v - 25569, "unix": lambda v: v / 86400, "jd": lambda v: v - 2440587.5, "mjd": lambda v: v - 40587}


def _clock(h, m, s, half):
    h, m, s = int(h), int(m), float((s or "0").replace(",", "."))
    if half:
        if not 1 <= h <= 12:
            return None
        h = h % 12 + (12 if half.lower() == "pm" else 0)
    return (h * 3600 + m * 60 + s) / 86400 if h < 24 and m < 60 and s < 60 else None


def parse(text, order="dmy") -> float | None:
    """Days since 1970, or None if this is not a date. Time zones are ignored: times stay as written."""
    t = str(text).strip()
    if not 6 <= len(t) <= 40:
        return None
    try:
        if m := _YMD.fullmatch(t):
            y, mo, d, rest = int(m[1]), int(m[3]), int(m[4]), m.groups()[4:]
        elif m := _NUM.fullmatch(t):
            # 8.12.2026 with dots is always day first
            d, mo, y, rest = int(m[1]), int(m[3]), int(m[4]), m.groups()[4:]
            if order == "mdy" and m[2] != ".":
                d, mo = mo, d
        elif m := _DMY.fullmatch(t):
            d, mo, y, rest = int(m[1]), _MONTHS[m[2][:3].lower()], int(m[3]), m.groups()[3:]
        elif m := _MDY.fullmatch(t):
            d, mo, y, rest = int(m[2]), _MONTHS[m[1][:3].lower()], int(m[3]), m.groups()[3:]
        else:
            return None
        part = _clock(*rest[1:]) if rest[0] else 0.0
        return None if part is None else (datetime(y, mo, d) - EPOCH).days + part
    except (ValueError, KeyError):
        return None


def parse_time(text) -> float | None:
    m = _CLOCK.fullmatch(str(text).strip())
    return _clock(*m.groups()) if m else None


def looks(text) -> bool:
    return parse(text, "dmy") is not None or parse(text, "mdy") is not None


def _all(texts, f):
    out = np.full(len(texts), np.nan)
    for i, t in enumerate(texts):
        if str(t).strip():
            v = f(t)
            if v is None:
                return None
            out[i] = v
    return out if np.isfinite(out).any() else None


def detect(texts):
    """(values, order) if every filled cell is a date and it is clear which number is the day; otherwise None."""
    first, second = (_all(texts, lambda t, o=o: parse(t, o)) for o in ("dmy", "mdy"))
    if first is not None and second is not None:
        return (first, "dmy") if np.array_equal(first, second, equal_nan=True) else None
    return (first, "dmy") if first is not None else (second, "mdy") if second is not None else None


def show(v: float, kind: str) -> str:
    if np.isnan(v):
        return ""
    try:
        t = EPOCH + timedelta(milliseconds=round(v * 86400000))
    except (OverflowError, ValueError):
        return f"{v:.8g}"
    clock = f"{t:%H:%M:%S}" + (f".{t.microsecond // 1000:03d}".rstrip("0") if t.microsecond else "")
    if kind == "time" and 0 <= v < 1:
        return clock
    day = f"{t.year:04d}-{t:%m-%d}"
    return day if clock == "00:00:00" else f"{day} {clock}"


def read(text, kind: str, order="dmy") -> float | None:
    """The reverse of show: what someone typed into a date column or axis."""
    t = str(text).strip()
    if t == "":
        return float("nan")
    v = parse(t, order)
    return parse_time(t) if v is None and kind == "time" else v


def convert(column, how: str) -> None:
    """Turn a column into dates, or back into plain numbers."""
    if how == "":
        column.date = ""
        return
    if how in _FROM_NUMBER:
        if column.is_text or column.date:
            raise ValueError("This conversion needs a column of numbers")
        out, kind, order = _FROM_NUMBER[how](column.values), "date", "dmy"
        ok = out[np.isfinite(out)]
        if not len(ok) or np.abs(ok).max() > 2_900_000:
            raise ValueError("These numbers are not dates of this kind")
    else:
        texts = [column.text(i) for i in range(len(column.values))]
        kind, order = ("time", "dmy") if how == "time" else ("date", how if how in ("dmy", "mdy") else "dmy")
        if how == "time":
            out = _all(texts, parse_time)
        elif how == "auto":
            got = detect(texts)
            if got is None and _all(texts, lambda t: parse(t, "dmy")) is not None:
                raise ValueError("It is not clear which number is the day. Choose Day / month / year or Month / day / year.")
            out, order = got or (None, "dmy")
        else:
            out = _all(texts, lambda t: parse(t, how))
        if out is None:
            bad = next((t for t in texts if t.strip() and (parse_time(t) if how == "time" else parse(t, order)) is None), "")
            raise ValueError(f"'{bad}' is not a date or time of this kind" if bad else "This column is empty")
    column.values, column.date, column.date_order = out, kind, order
