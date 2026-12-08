"""Project data model. Column arrays are never modified in place: undo snapshots share them."""
from __future__ import annotations

import io
import json
import os
import tempfile
import uuid
import zipfile
import copy
import math
from dataclasses import asdict, dataclass, field, fields

import numpy as np

from . import dates
from . import formula as fx

ROLES = ["X", "Y", "Z", "xErr", "xErr-", "xErr+", "yErr", "yErr-", "yErr+", "Label", "None"]
FORMAT_VERSION = 1


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def parse_number(text) -> float | None:
    s = str(text).strip()
    if s == "" or s in ("--", "NA", "N/A"):
        return float("nan")
    if "_" in s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def to_array(values) -> np.ndarray:
    """Float array if every entry is a number or blank, otherwise a text array."""
    if isinstance(values, np.ndarray) and values.dtype.kind in "fiub":
        return values.astype(float)
    nums = [parse_number("" if v is None else v) for v in values]
    if all(n is not None for n in nums):
        return np.array(nums, dtype=float)
    return np.array(["" if v is None else str(v) for v in values], dtype=str)


def col_letter(i: int) -> str:
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


@dataclass
class Column:
    name: str
    role: str = "Y"
    long_name: str = ""
    units: str = ""
    comments: str = ""
    formula: str = ""
    error: str = ""
    owner: str = ""               # id of the operation that fills this column
    masked: list[int] = field(default_factory=list)  # rows left out of analysis; replaced, never changed in place
    date: str = ""                # "", "date" or "time"; the values are then days since 1970
    date_order: str = "dmy"       # how to read 8/12/2026
    id: str = field(default_factory=new_id)
    values: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hidden = None                 # rows taken out by the sheet's filter; worked out again when needed, so not a saved field

    @property
    def is_text(self) -> bool:
        return self.values.dtype.kind == "U"

    def text(self, i: int, precise: bool = True) -> str:
        """A cell as shown."""
        if not 0 <= i < len(self.values):
            return ""
        return dates.show(self.values[i], self.date) if self.date else cell_text(self.values[i], precise)

    @property
    def label(self) -> str:
        return self.long_name or self.name

    @property
    def axis_label(self) -> str:
        return f"{self.label} ({self.units})" if self.units else self.label

    def numbers(self) -> np.ndarray:
        if not self.is_text:
            return self.values
        return np.array([np.nan if (n := parse_number(v)) is None else n for v in self.values])

    def mask_array(self, n: int) -> np.ndarray:
        out = np.zeros(n, dtype=bool)
        out[[i for i in self.masked if 0 <= i < n]] = True
        return out

    def hidden_array(self, n: int) -> np.ndarray:
        out = np.zeros(n, dtype=bool)
        if self.hidden is not None:
            k = min(n, len(self.hidden))
            out[:k] = self.hidden[:k]
        return out

    def set_mask(self, rows, on: bool) -> None:
        rows = {int(r) for r in rows if 0 <= r < len(self.values)}
        self.masked = sorted(set(self.masked) | rows if on else set(self.masked) - rows)

    def usable(self) -> np.ndarray:
        """Numbers for analysis: masked and filtered points are blank."""
        v = self.numbers()
        if not self.masked and self.hidden is None:
            return v
        return np.where(self.mask_array(len(v)) | self.hidden_array(len(v)), np.nan, v)

    def set_cells(self, cells: dict[int, str]) -> None:
        if not cells:
            return
        size = max(len(self.values), max(cells) + 1)
        nums = {r: dates.read(t, self.date, self.date_order) if self.date else parse_number(t) for r, t in cells.items()}
        if not self.is_text and all(v is not None for v in nums.values()):
            out = np.full(size, np.nan)
            out[: len(self.values)] = self.values
            for r, v in nums.items():
                out[r] = v
        else:
            out = [self.text(i) for i in range(len(self.values))] + [""] * (size - len(self.values))
            self.date = ""
            for r, t in cells.items():
                out[r] = str(t)
            out = to_array(out)
            found = dates.detect(out) if out.dtype.kind == "U" else None
            if found:
                out, self.date_order = found
                self.date = "date"
        n = len(out)
        while n and (out[n - 1] == "" if out.dtype.kind == "U" else np.isnan(out[n - 1])):
            n -= 1
        self.values = out[:n].copy()
        if not n:
            self.date = ""


def cell_text(v, precise: bool = True) -> str:
    if isinstance(v, str):
        return str(v)
    if np.isnan(v):
        return ""
    return repr(float(v)).removesuffix(".0") if precise else f"{v:.8g}"


FILTERS = {"gt": "is greater than", "ge": "is at least", "lt": "is less than", "le": "is at most", "between": "is between",
           "outside": "is outside", "eq": "equals", "ne": "does not equal", "has": "contains", "hasnot": "does not contain",
           "filled": "is not blank", "blank": "is blank"}


def _passes(c: Column, f: dict, n: int) -> np.ndarray:
    """Which of n rows satisfy one filter condition."""
    op, a, b = f["op"], str(f.get("a", "")).strip(), str(f.get("b", "")).strip()
    v = c.numbers()
    v = np.concatenate([v, np.full(n - len(v), np.nan)])
    text = np.array([c.text(i).strip() for i in range(n)], dtype=str)
    number = (lambda t: dates.read(t, c.date, c.date_order)) if c.date else parse_number
    if op in ("filled", "blank"):
        return (text != "") == (op == "filled")
    if op in ("has", "hasnot"):
        low = a.lower()
        return np.array([(low in t.lower()) == (op == "has") for t in text], dtype=bool)
    x = number(a) if a else None
    if op in ("eq", "ne"):
        same = v == x if x is not None and not np.isnan(x) and not c.is_text else text == a
        return same if op == "eq" else ~same
    if x is None:
        raise ValueError(f"'{a}' is not a {'date' if c.date else 'number'}")
    if op in ("between", "outside"):
        y = number(b) if b else None
        if y is None:
            raise ValueError(f"'{b}' is not a {'date' if c.date else 'number'}")
        inside = (v >= min(x, y)) & (v <= max(x, y))
        return inside if op == "between" else ~inside & ~np.isnan(v)
    return {"gt": np.greater, "ge": np.greater_equal, "lt": np.less, "le": np.less_equal}[op](v, x)


@dataclass
class Sheet:
    name: str = "Sheet1"
    id: str = field(default_factory=new_id)
    columns: list[Column] = field(default_factory=list)
    filters: list = field(default_factory=list)  # [{"col", "op", "a", "b"}, ...], all must hold; replaced, never changed in place

    @property
    def nrows(self) -> int:
        return max((len(c.values) for c in self.columns), default=0)

    def add(self, values=(), role="Y", long_name="", units="", comments="") -> Column:
        used = {c.name for c in self.columns}
        i = len(self.columns)
        while col_letter(i) in used:
            i += 1
        col = Column(col_letter(i), role, long_name, units, comments, values=to_array(values))
        self.columns.append(col)
        return col

    def column(self, cid) -> Column | None:
        return next((c for c in self.columns if c.id == cid or c.name == cid), None)

    def x_for(self, col: Column, role: str = "X") -> Column | None:
        i = self.columns.index(col)
        left = [c for c in self.columns[:i] if c.role == role]
        right = [c for c in self.columns[i + 1:] if c.role == role]
        return left[-1] if left else (right[0] if right else None)

    def err_for(self, col: Column) -> Column | None:
        for c in self.columns[self.columns.index(col) + 1:]:
            if c.role == "yErr":
                return c
            if c.role in ("X", "Y", "Z"):
                return None
        return None

    def errors_for(self, y: Column, x: Column | None) -> dict:
        """Error columns that belong to a curve, as settings of its Plot."""
        out: dict = {}
        for start, kinds in ((y, "xy"), (x, "x")):
            for c in self.columns[self.columns.index(start) + 1:] if start is not None else []:
                if c.role in ("X", "Y", "Z"):
                    break
                if "Err" in c.role and c.role[0] in kinds:
                    name = c.role[0] + "err" + {"-": "_lo", "+": "_hi"}.get(c.role[-1], "") + "_id"
                    out.setdefault(name, c.id)
        return out

    def sort_by(self, col: Column, descending=False) -> None:
        n = self.nrows
        if col.is_text:
            key = np.concatenate([col.values, np.full(n - len(col.values), "")])
        else:
            key = np.concatenate([col.values, np.full(n - len(col.values), np.nan)])
        order = np.argsort(key, kind="stable")
        if descending:
            order = order[::-1]
            if not col.is_text:
                blank = np.isnan(key[order])
                order = np.concatenate([order[~blank], order[blank]])
        for c in self.columns:
            pad = n - len(c.values)
            full = np.concatenate([c.values, np.full(pad, "" if c.is_text else np.nan)])
            c.values = full[order]
            if c.masked:
                c.masked = np.flatnonzero(c.mask_array(n)[order]).tolist()

    def apply_filter(self) -> None:
        n = self.nrows
        keep, active = np.ones(n, dtype=bool), False
        for f in self.filters:
            c = next((c for c in self.columns if c.id == f["col"]), None)
            if c is not None:
                keep &= _passes(c, f, n)
                active = True
        for c in self.columns:
            c.hidden = ~keep if active else None

    def recalculate(self) -> None:
        self._formulas()
        self.apply_filter()

    def _formulas(self) -> None:
        """Evaluate formulas in dependency order; a cycle is reported on its columns."""
        pending = []
        for c in self.columns:
            c.error = ""
            if c.formula.strip():
                pending.append(c)
        while pending:
            waiting = {c.name for c in pending}
            ready = []
            for c in pending:
                try:
                    if not waiting & set(fx.names(c.formula)):
                        ready.append(c)
                except fx.FormulaError as exc:
                    c.error = str(exc)
            pending = [c for c in pending if not c.error]
            if not ready:
                for c in pending:
                    if not c.error:
                        c.error = "Circular or broken reference"
                return
            for c in ready:
                self._evaluate(c)
            # A column that depends on a failed one still runs, on the old values.
            pending = [c for c in pending if c not in ready]

    def _evaluate(self, col: Column) -> None:
        try:
            refs = set(fx.names(col.formula))
            others = [c for c in self.columns if c is not col and not c.formula.strip()]
            used = [c for c in self.columns if c.name in refs]
            n = max((len(c.values) for c in (used or others)), default=0)
            env = {"i": np.arange(1, n + 1, dtype=float)}
            for c in used:
                v = c.numbers()
                env[c.name] = np.concatenate([v, np.full(max(0, n - len(v)), np.nan)])[:n]
            out = np.asarray(fx.evaluate(col.formula, env), dtype=float)
            out = np.broadcast_to(out, (n,))
            if col.is_text or not np.array_equal(out, col.values, equal_nan=True):
                col.values = out.copy()
        except (fx.FormulaError, ValueError, TypeError) as exc:
            col.error = str(exc)


@dataclass
class Workbook:
    name: str = "Book1"
    id: str = field(default_factory=new_id)
    sheets: list[Sheet] = field(default_factory=list)

    def add_sheet(self, name: str) -> Sheet:
        used = {s.name for s in self.sheets}
        base, k = name, 2
        while name in used:
            name, k = f"{base} {k}", k + 1
        self.sheets.append(Sheet(name))
        return self.sheets[-1]


@dataclass
class Plot:
    kind: str = "line"
    sheet_id: str = ""
    x_id: str | None = None
    y_id: str = ""
    z_id: str | None = None       # third column: contour Z, or the upper edge of a band
    yerr_id: str | None = None
    yerr_lo_id: str | None = None  # different errors downwards and upwards
    yerr_hi_id: str | None = None
    xerr_id: str | None = None
    xerr_lo_id: str | None = None
    xerr_hi_id: str | None = None
    label: str = ""
    color: str = ""
    line_width: float = 1.5
    line_style: str = "-"
    marker: str = "o"
    marker_size: float = 5.0
    alpha: float = 1.0
    bins: int = 0                 # histogram; 0 = automatic
    group_id: str | None = None   # statistics graphs: column with the group of each value
    split_id: str | None = None   # and one that divides each group again, in different colours
    show_points: bool = False     # statistics graphs: also draw every value
    spread: str = "sd"            # error bars of means: sd | sem | ci | none
    cmap: str = "viridis"
    visible: bool = True
    in_legend: bool = True
    id: str = field(default_factory=new_id)


@dataclass
class Axis:
    label: str = ""
    min: float | None = None
    max: float | None = None
    scale: str = "linear"
    grid: bool = False
    step: float | None = None     # distance between major ticks; None = automatic
    reverse: bool = False
    show_label: bool = True
    label_pos: list | None = None  # fraction of the layer; None = automatic
    break_from: float | None = None  # this part of the axis is cut out
    break_to: float | None = None
    format: str = "auto"          # of the numbers: auto | decimal | sci | eng | percent
    decimals: int = -1            # -1 = automatic
    tick_dir: str = "in"          # in | out | inout | none
    tick_len: float = 0.0         # 0 = automatic
    tick_size: float = 0.0        # of the numbers; 0 = automatic
    angle: float = 0.0            # of the numbers
    minor: bool = True
    numbers: bool = True
    opposite: bool = True         # frame and ticks on the opposite side
    second: str = ""              # formula for a second scale on the opposite side, e.g. 12398.4/x
    second_label: str = ""


@dataclass
class Layer:
    title: str = ""
    x: Axis = field(default_factory=Axis)
    y: Axis = field(default_factory=Axis)
    legend: bool = True
    legend_loc: str = "best"
    legend_pos: list | None = None  # top left corner, fraction of the layer; None = use legend_loc
    legend_size: float = 0.0        # 0 = automatic
    legend_columns: int = 1
    legend_frame: bool = False
    title_pos: list | None = None
    rect: list | None = None        # left, bottom, width, height as a fraction of the page; None = automatic
    inset: bool = False             # an extra layer placed freely on the page
    twin: bool = False              # a right Y axis on the panel before it
    z: Axis = field(default_factory=Axis)  # third axis of a 3D graph, or the colour scale
    elev: float = 25.0              # viewing direction of a 3D graph, degrees
    azim: float = -60.0
    degrees: bool = True            # polar graphs: angles are in degrees
    north: bool = False             # polar graphs: zero is at the top
    signif: str = ""                # statistics graphs: mark groups that differ; "" | welch | mw
    id: str = field(default_factory=new_id)
    plots: list[Plot] = field(default_factory=list)


@dataclass
class Shape:
    """Text or a drawing on a graph. Coordinates depend on `attach`."""
    kind: str = "text"            # text | arrow | line | rect | ellipse | hline, vline: across the layer at an axis value
    x: float = 0.5
    y: float = 0.5
    x2: float = 0.5
    y2: float = 0.5
    attach: str = "layer"         # page, layer: fractions of it | data: axis values
    layer_id: str = ""
    text: str = ""
    size: float = 11.0
    bold: bool = False
    italic: bool = False
    rotation: float = 0.0
    color: str = "#000000"
    stroke: float = 1.5
    line_style: str = "-"
    filled: bool = False
    fill: str = "#fff2cc"
    visible: bool = True
    id: str = field(default_factory=new_id)


@dataclass
class Graph:
    name: str = "Graph1"
    id: str = field(default_factory=new_id)
    layout: str = "single"        # single | double_y | panels
    columns: int = 1              # panels: how many side by side
    share_x: bool = True          # panels above each other touch and have one X axis
    share_y: bool = False
    letters: bool = False         # mark panels (a), (b), ...
    layers: list[Layer] = field(default_factory=lambda: [Layer()])
    width: float = 6.4
    height: float = 4.8
    font_size: float = 11.0
    show_masked: bool = True
    objects: list[Shape] = field(default_factory=list)

    def layer(self, lid) -> Layer | None:
        return next((la for la in self.layers if la.id == lid), None)

    def shape(self, oid) -> Shape | None:
        return next((o for o in self.objects if o.id == oid), None)

    def plot(self, pid) -> Plot | None:
        return next((p for la in self.layers for p in la.plots if p.id == pid), None)

    def boxes(self) -> list[list[Layer]]:
        """The panels: each is a layer, followed by the one for its right Y axis if any."""
        out: list[list[Layer]] = []
        for la in self.layers:
            if not la.inset:
                if out and (la.twin or (self.layout == "double_y" and len(out[-1]) == 1)):
                    out[-1].append(la)
                else:
                    out.append([la])
        return out

    def mates(self, la: Layer) -> list[Layer]:
        """The layers that share a layer's box, itself included."""
        return next((b for b in self.boxes() if la in b), [la])

    def can_remove(self, la: Layer) -> bool:
        return la.inset or la is not self.mates(la)[0] or len(self.boxes()) > 1

    def remove_layer(self, la: Layer) -> None:
        if not self.can_remove(la):
            raise ValueError("The main layer of a graph cannot be removed")
        gone = self.mates(la) if la is self.mates(la)[0] else [la]
        self.layers[:] = [x for x in self.layers if x not in gone]
        ids = {x.id for x in gone}
        self.objects[:] = [o for o in self.objects if o.layer_id not in ids]
        if len(self.boxes()) == 1:
            self.layout = "single" if len(self.boxes()[0]) == 1 else "double_y"
        elif not la.inset and self.layout == "panels":
            self._loosen()

    def _loosen(self) -> None:
        """Let the automatic layout place the panels again."""
        for la in self.layers:
            if not la.inset:
                la.rect = la.title_pos = la.x.label_pos = la.y.label_pos = None

    def arrange(self, columns: int, share_x=False, share_y=False) -> None:
        n = len(self.boxes())
        if n < 2:
            raise ValueError("This graph has only one panel. Add a panel or combine graphs first.")
        if self.layout == "double_y":
            self.layers[1].twin = True
        self.layout, self.columns, self.share_x, self.share_y = "panels", max(1, min(columns, n)), share_x, share_y
        rows = math.ceil(n / self.columns)
        self.width = min(40.0, max(6.4, round(3.4 * self.columns, 1)))
        self.height = min(40.0, max(4.8 if rows > 1 else 3.6, round((1.9 if share_x else 2.8) * rows, 1)))
        self._loosen()

    def add_panel(self, la: Layer | None = None) -> Layer:
        if self.layout == "double_y":
            for x in self.boxes()[0][1:]:
                x.twin = True
        first = len(self.boxes()) == 1
        la = la or Layer()
        self.layers.insert(sum(not x.inset for x in self.layers), la)
        n = len(self.boxes())
        if first:
            self.layout = "panels"
            self.arrange(2)
        elif self.columns == 1 or n > self.columns * math.ceil((n - 1) / self.columns):
            self.arrange(self.columns, self.share_x, self.share_y)  # a new row: the page grows
        else:
            self._loosen()
        return la

    def split(self) -> None:
        """Give every curve its own panel."""
        box = self.boxes()
        plots = [p for la in box[0] for p in la.plots]
        if len(box) > 1 or len(plots) < 2:
            raise ValueError("Splitting needs a graph with one panel and at least two curves")
        base = box[0][0]
        new = []
        for k, p in enumerate(plots):
            la = base if k == 0 else Layer(x=copy.deepcopy(base.x), legend=base.legend, legend_loc=base.legend_loc)
            la.plots = [p]
            new.append(la)
        base.y.min = base.y.max = None
        self.layers[:] = new + [la for la in self.layers if la.inset]
        self.layout = "panels"
        self.arrange(1, True)

    def add_inset(self) -> Layer:
        k = sum(la.inset for la in self.layers)
        self.layers.append(Layer(inset=True, legend=False, rect=[0.55 - 0.04 * (k % 4), 0.55 - 0.04 * (k % 4), 0.3, 0.28]))
        return self.layers[-1]

    def add_right_y(self, la: Layer | None = None) -> Layer:
        box = self.mates(la) if la and not la.inset else self.boxes()[0]
        if len(box) > 1:
            raise ValueError("This panel already has a right Y axis")
        if self.layout == "single":
            self.layout = "double_y"
        self.layers.insert(self.layers.index(box[0]) + 1, Layer(rect=box[0].rect, twin=self.layout == "panels"))
        return self.layers[self.layers.index(box[0]) + 1]


@dataclass
class Note:
    name: str = "Notes1"
    id: str = field(default_factory=new_id)
    text: str = ""


@dataclass
class Operation:
    """Recipe of a live result. Its dicts and lists are replaced, never changed in place: undo shares them."""
    kind: str                     # fit | analysis | measure
    name: str
    params: dict
    sheet_id: str                 # the data it reads
    x_id: str | None
    y_id: str
    err_id: str | None = None
    label: str = ""
    outputs: list = field(default_factory=list)  # [[sheet id, [column ids]], ...]
    note_id: str = ""
    auto: bool = True
    stamp: str = ""               # fingerprint of the data behind the current result
    error: str = ""
    rows: list = field(default_factory=list)     # measurements
    summary: dict = field(default_factory=dict)  # fitted values
    id: str = field(default_factory=new_id)


def _build(cls, d: dict, **extra):
    """Build a dataclass, ignoring keys written by newer versions."""
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in known and k not in extra}, **extra)


@dataclass
class Project:
    books: list[Workbook] = field(default_factory=list)
    graphs: list[Graph] = field(default_factory=list)
    notes: list[Note] = field(default_factory=list)
    operations: list[Operation] = field(default_factory=list)

    @property
    def items(self) -> list:
        return [*self.books, *self.graphs, *self.notes]

    def item(self, iid):
        return next((x for x in self.items if x.id == iid), None)

    def sheet(self, sid) -> Sheet | None:
        return next((s for b in self.books for s in b.sheets if s.id == sid), None)

    def book_of(self, sid) -> Workbook | None:
        return next((b for b in self.books if any(s.id == sid for s in b.sheets)), None)

    def _name(self, prefix: str) -> str:
        used = {x.name for x in self.items}
        k = 1
        while f"{prefix}{k}" in used:
            k += 1
        return f"{prefix}{k}"

    def new_book(self, name: str | None = None, empty=False) -> Workbook:
        used = {x.name for x in self.items}
        b = Workbook(name if name and name not in used else self._name(name or "Book"))
        s = b.add_sheet("Sheet1")
        if not empty:
            s.add(role="X")
            s.add(role="Y")
        self.books.append(b)
        return b

    def new_graph(self, layout="single", layers=1) -> Graph:
        g = Graph(self._name("Graph"), layout=layout, layers=[Layer() for _ in range(layers)])
        self.graphs.append(g)
        return g

    def combine(self, graphs: list[Graph], columns: int, share_x=False) -> Graph:
        """A new graph with copies of other graphs as its panels."""
        from .render import PALETTE
        if len(graphs) < 2:
            raise ValueError("Choose at least two graphs")
        n = sum(len(g.boxes()) for g in graphs)
        columns = max(1, min(columns, n))
        rows = math.ceil(n / columns)
        out = self.new_graph("panels")
        out.layers, out.font_size = [], graphs[0].font_size
        insets, at = [], 0
        for g in copy.deepcopy(graphs):
            row, col = divmod(at, columns)
            # Things placed on the old page go to the same place in the new panel.
            spot = lambda x, y: ((col + x) / columns, 1 - (row + 1 - y) / rows)
            at += len(g.boxes())
            for box in g.boxes():
                for la in box[1:]:
                    la.twin = True
            ids, k = {}, 0
            for la in g.layers:
                ids[la.id] = new = new_id()
                la.id = new
                if la.inset:
                    x, y, w, h = la.rect
                    la.rect = [*spot(x, y), w / columns, h / rows]
                for p in la.plots:
                    p.id, p.color, k = new_id(), p.color or PALETTE[k % len(PALETTE)], k + 1
            out.layers += [la for la in g.layers if not la.inset]
            insets += [la for la in g.layers if la.inset]
            for o in g.objects:
                o.id, o.layer_id = new_id(), ids.get(o.layer_id, g.layers[0].id)
                if o.attach == "page":
                    (o.x, o.y), (o.x2, o.y2) = spot(o.x, o.y), spot(o.x2, o.y2)
                out.objects.append(o)
        out.arrange(columns, share_x)
        out.layers += insets
        return out

    def new_note(self, text="", prefix="Notes") -> Note:
        self.notes.append(Note(self._name(prefix), text=text))
        return self.notes[-1]

    def remove(self, iid) -> None:
        for group in (self.books, self.graphs, self.notes):
            group[:] = [x for x in group if x.id != iid]

    def recalculate(self, force=()) -> None:
        from . import operations
        for b in self.books:
            for s in b.sheets:
                s.recalculate()
        if self.operations:
            operations.refresh(self, force)

    def operation(self, oid) -> Operation | None:
        return next((o for o in self.operations if o.id == oid), None)

    # -- serialisation: used for both saving and undo ------------------------------
    def snapshot(self) -> tuple[dict, dict[str, np.ndarray]]:
        arrays, books = {}, []
        for b in self.books:
            sheets = []
            for s in b.sheets:
                cols = []
                for c in s.columns:
                    arrays[c.id] = c.values
                    cols.append({f.name: getattr(c, f.name) for f in fields(c) if f.name != "values"})
                sheets.append({"id": s.id, "name": s.name, "columns": cols, "filters": s.filters})
            books.append({"id": b.id, "name": b.name, "sheets": sheets})
        meta = {"format": "ordinate", "version": FORMAT_VERSION, "books": books,
                "graphs": [asdict(g) for g in self.graphs], "notes": [asdict(n) for n in self.notes],
                "operations": [asdict(o) for o in self.operations]}
        return meta, arrays

    @classmethod
    def restore(cls, meta: dict, arrays: dict) -> "Project":
        p = cls()
        for b in meta["books"]:
            sheets = [Sheet(s["name"], s["id"],
                            [_build(Column, c, values=arrays[c["id"]]) for c in s["columns"]], s.get("filters", []))
                      for s in b["sheets"]]
            for s in sheets:
                if s.filters:
                    s.apply_filter()
            p.books.append(Workbook(b["name"], b["id"], sheets))
        for g in meta["graphs"]:
            layers = [_build(Layer, la, x=_build(Axis, la["x"]), y=_build(Axis, la["y"]), z=_build(Axis, la.get("z", {})),
                             plots=[_build(Plot, q) for q in la["plots"]]) for la in g["layers"]]
            p.graphs.append(_build(Graph, g, layers=layers, objects=[_build(Shape, o) for o in g.get("objects", [])]))
        p.notes = [_build(Note, n) for n in meta["notes"]]
        p.operations = [_build(Operation, o) for o in meta.get("operations", [])]
        return p

    def save(self, path: str) -> None:
        self.write(*self.snapshot(), path)

    @staticmethod
    def write(meta: dict, arrays: dict, path: str) -> None:
        folder = os.path.dirname(os.path.abspath(path))
        fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as fh, zipfile.ZipFile(fh, "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr("project.json", json.dumps(meta, indent=1))
                for cid, arr in arrays.items():
                    buf = io.BytesIO()
                    np.save(buf, arr, allow_pickle=False)
                    z.writestr(f"data/{cid}.npy", buf.getvalue())
            mode = os.stat(path).st_mode & 0o777 if os.path.exists(path) else 0o644
            os.chmod(tmp, mode)
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    @classmethod
    def load(cls, path: str) -> "Project":
        try:
            with zipfile.ZipFile(path) as z:
                meta = json.loads(z.read("project.json"))
                if meta.get("format") != "ordinate":
                    raise ValueError("Not an Ordinate project file")
                if meta["version"] > FORMAT_VERSION:
                    raise ValueError("This project was saved by a newer version of Ordinate")
                arrays = {n[5:-4]: np.load(io.BytesIO(z.read(n)), allow_pickle=False)
                          for n in z.namelist() if n.startswith("data/") and n.endswith(".npy")}
            return cls.restore(meta, arrays)
        except (zipfile.BadZipFile, KeyError, TypeError) as exc:
            raise ValueError(f"The project file is damaged or not an Ordinate project ({exc})") from exc
