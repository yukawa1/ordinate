"""Safe evaluator for column formulas and custom fit functions.

Project files can contain formulas, so opening a file must never run arbitrary
code. Only arithmetic, comparisons and the functions listed here are allowed.
"""
from __future__ import annotations

import ast
import operator
import re

import numpy as np
from scipy import special


class FormulaError(ValueError):
    pass


FUNCTIONS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "asin": np.arcsin, "acos": np.arccos,
    "atan": np.arctan, "atan2": np.arctan2, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "exp": np.exp, "ln": np.log, "log": np.log10, "log10": np.log10, "log2": np.log2,
    "sqrt": np.sqrt, "abs": np.abs, "sign": np.sign, "floor": np.floor, "ceil": np.ceil,
    "round": np.round, "mod": np.mod, "erf": special.erf, "erfc": special.erfc,
    "gamma": special.gamma, "where": np.where, "minimum": np.minimum, "maximum": np.maximum,
    "mean": np.nanmean, "std": lambda v: np.nanstd(v, ddof=1), "min": np.nanmin,
    "max": np.nanmax, "sum": np.nansum, "median": np.nanmedian,
    "cumsum": np.nancumsum, "diff": lambda v: np.diff(v, prepend=np.nan),
}
CONSTANTS = {"pi": np.pi, "e": np.e}
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: np.power, ast.Mod: np.mod,
        ast.FloorDiv: np.floor_divide, ast.BitAnd: np.logical_and, ast.BitOr: np.logical_or}
_CMP = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
        ast.Eq: operator.eq, ast.NotEq: operator.ne}


def parse(text: str) -> ast.expr:
    src = text.strip().lstrip("=").replace("^", "**")
    src = re.sub(r"\bcol\(\s*[\"']?(\w+)[\"']?\s*\)", r"(\1)", src)
    if len(src) > 2000:
        raise FormulaError("Formula is too long")
    try:
        return ast.parse(src, mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise FormulaError(f"Cannot read formula: {text}") from exc


def names(text: str) -> list[str]:
    """Free variable names in order of appearance (functions and constants excluded)."""
    tree = parse(text)
    calls = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    found = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and id(n) not in calls]
    found.sort(key=lambda n: n.col_offset)
    return list(dict.fromkeys(n.id for n in found if n.id not in CONSTANTS))


def evaluate(text: str, variables: dict):
    def ev(n):
        if isinstance(n, ast.Constant):
            if isinstance(n.value, (int, float)):
                return np.float64(n.value)
        elif isinstance(n, ast.Name):
            if n.id in variables:
                return variables[n.id]
            if n.id in CONSTANTS:
                return CONSTANTS[n.id]
            raise FormulaError(f"Unknown name: {n.id}")
        elif isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            return _BIN[type(n.op)](ev(n.left), ev(n.right))
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        elif isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in _CMP:
            return _CMP[type(n.ops[0])](ev(n.left), ev(n.comparators[0]))
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            if n.func.id not in FUNCTIONS:
                raise FormulaError(f"Unknown function: {n.func.id}")
            return FUNCTIONS[n.func.id](*[ev(a) for a in n.args])
        raise FormulaError(f"Not allowed in a formula: {type(n).__name__}")

    tree = parse(text)
    try:
        with np.errstate(all="ignore"):
            return ev(tree)
    except FormulaError:
        raise
    except Exception as exc:
        raise FormulaError(str(exc)) from exc
