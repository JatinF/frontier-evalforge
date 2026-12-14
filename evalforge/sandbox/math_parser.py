"""Constrained mathematical expression parser preventing arbitrary code execution via sympify."""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable

_BINARY_OPS: dict[type[ast.AST], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.AST], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Callable[[float], float]] = {
    "abs": abs,
    "sqrt": math.sqrt,
    "floor": lambda x: float(math.floor(x)),
    "ceil": lambda x: float(math.ceil(x)),
}

_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

MAX_EXPR_LENGTH = 256
MAX_EXPONENT = 1000.0


def safe_parse_math_value(expression: str) -> float:
    """Safely parse and evaluate a numeric/arithmetic expression using a strict AST allowlist.

    Replaces unrestricted `sympy.sympify()` (which internally invokes `eval()`).
    """
    cleaned = expression.strip().replace("^", "**")
    if not cleaned or len(cleaned) > MAX_EXPR_LENGTH:
        raise ValueError("Expression is empty or exceeds maximum allowed length")

    tree = ast.parse(cleaned, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[node.id]
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
                raise ValueError(f"Exponent {right} exceeds safety limit {MAX_EXPONENT}")
            return _BINARY_OPS[type(node.op)](left, right)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _SAFE_FUNCS
            and len(node.args) == 1
            and not node.keywords
        ):
            return _SAFE_FUNCS[node.func.id](_eval(node.args[0]))
        raise ValueError(f"Disallowed mathematical AST construct: {type(node).__name__}")

    val = _eval(tree)
    if not math.isfinite(val):
        raise ValueError("Expression evaluated to non-finite value")
    return val
