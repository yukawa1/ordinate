"""Graph templates: the look of a graph without its data, stored as JSON."""
from __future__ import annotations

import json
import os
import re

from .model import Graph, Layer

PLOT = ("kind", "color", "line_width", "line_style", "marker", "marker_size", "alpha", "cmap", "show_points", "spread")
LAYER = ("legend", "legend_loc", "legend_pos", "legend_size", "legend_columns", "legend_frame", "degrees", "north", "elev", "azim")
PLACE = ("rect", "title_pos")
AXIS = ("scale", "grid", "reverse", "show_label", "format", "decimals", "tick_dir", "tick_len", "tick_size", "angle", "minor", "numbers", "opposite")
PAGE = ("width", "height", "font_size", "show_masked", "columns", "share_x", "share_y", "letters")


def _style(**kw):
    return {"all_plots": kw}


BUILTIN = {
    "Journal, one column": {"page": {"width": 3.5, "height": 2.7, "font_size": 8.0}, **_style(line_width=1.0, marker_size=3.0)},
    "Journal, two columns": {"page": {"width": 7.1, "height": 4.5, "font_size": 9.0}, **_style(line_width=1.2, marker_size=4.0)},
    "Presentation": {"page": {"width": 10.0, "height": 5.6, "font_size": 18.0}, **_style(line_width=2.5, marker_size=8.0)},
    "Default": {"page": {"width": 6.4, "height": 4.8, "font_size": 11.0}, **_style(line_width=1.5, marker_size=5.0)},
}


def _take(obj, names) -> dict:
    return {n: getattr(obj, n) for n in names}


def extract(g: Graph) -> dict:
    return {"page": _take(g, PAGE), "layout": g.layout,
            "layers": [_take(la, LAYER) | {"place": _take(la, PLACE), "inset": la.inset,
                                          "x": _take(la.x, AXIS) | {"place": la.x.label_pos}, "y": _take(la.y, AXIS) | {"place": la.y.label_pos},
                                          "plots": [_take(p, PLOT) for p in la.plots]} for la in g.layers]}


def _put(obj, d: dict, names):
    """Copy values, ignoring any of the wrong type: a template file may have been edited by hand."""
    for n in names:
        if n not in d:
            continue
        new, old = d[n], getattr(obj, n)
        if isinstance(old, float) and isinstance(new, int) and not isinstance(new, bool):
            new = float(new)
        place = new is None or (isinstance(new, list) and all(isinstance(v, (int, float)) for v in new) and len(new) == (4 if n == "rect" else 2))
        if place if n in ("rect", "title_pos", "legend_pos", "label_pos") else type(new) is type(old):
            setattr(obj, n, list(new) if isinstance(new, list) else new)


def apply(t: dict, g: Graph) -> None:
    """Give a graph the look of a template. Data, labels, ranges and drawn objects stay."""
    _put(g, t.get("page", {}), PAGE)
    layers = t.get("layers", [])
    same = len(layers) == len(g.layers) and t.get("layout") == g.layout and [x.get("inset") for x in layers] == [x.inset for x in g.layers]
    seen: dict = {}
    for k, la in enumerate(g.layers):
        src = layers[min(k, len(layers) - 1)] if layers else {}
        _put(la, src, LAYER)
        if same:
            _put(la, src.get("place", {}), PLACE)
        for name in ("x", "y"):
            a = src.get(name, {})
            _put(getattr(la, name), a, AXIS)
            if same and "place" in a:
                _put(getattr(la, name), {"label_pos": a["place"]}, ["label_pos"])
        pool = [p for x in layers for p in x.get("plots", [])]
        for p in la.plots:
            # The first scatter takes the look of the template's first scatter, and so on.
            kin = [q for q in pool if q.get("kind") == p.kind] or pool
            if kin:
                i = seen.get(p.kind, 0)
                seen[p.kind] = i + 1
                _put(p, kin[i % len(kin)], [f for f in PLOT if f != "kind"])
            _put(p, t.get("all_plots", {}), [f for f in PLOT if f != "kind"])


def kinds(t: dict) -> list[str]:
    return [p.get("kind", "line") for la in t.get("layers", []) for p in la.get("plots", [])]


def layers_for(t: dict) -> tuple[str, list[Layer]]:
    """Layout and empty layers for a new graph made from a template."""
    src = t.get("layers") or [{}]
    layout = t.get("layout", "single")
    return (layout if layout in ("single", "double_y", "panels") else "single",
            [Layer(inset=bool(s.get("inset")), rect=[0.55, 0.55, 0.3, 0.28] if s.get("inset") else None) for s in src])


# -- files ------------------------------------------------------------------------
def _path(folder, name):
    clean = re.sub(r"[^\w .,()+-]", "_", name).strip(" .")
    if not clean:
        raise ValueError("Give the template a name")
    return os.path.join(folder, clean + ".json")


def save(folder: str, name: str, t: dict) -> str:
    os.makedirs(folder, exist_ok=True)
    path = _path(folder, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"format": "ordinate-template", **t}, fh, indent=1)
    return os.path.basename(path)[:-5]


def names(folder: str) -> list[str]:
    return sorted(f[:-5] for f in os.listdir(folder) if f.endswith(".json")) if os.path.isdir(folder) else []


def load(folder: str, name: str) -> dict:
    if name in BUILTIN and name not in names(folder):
        return BUILTIN[name]
    try:
        with open(_path(folder, name), encoding="utf-8") as fh:
            t = json.load(fh)
        if t.get("format") != "ordinate-template":
            raise ValueError
        extractable = all(isinstance(la, dict) and isinstance(la.get("plots", []), list) for la in t.get("layers", []))
        if not extractable:
            raise ValueError
        return t
    except (ValueError, AttributeError, TypeError):
        raise ValueError(f"'{name}' is not a valid graph template") from None


def delete(folder: str, name: str) -> None:
    os.remove(_path(folder, name))
