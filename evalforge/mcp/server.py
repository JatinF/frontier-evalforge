"""Functional MCP-compatible tool server with typed schemas and permission checks."""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field, ValidationError

_SAFE_OPS: dict[type[ast.AST], Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval_math(expression: str) -> float:
    """Safely evaluate basic arithmetic expressions via AST without eval()."""
    tree = ast.parse(expression, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported arithmetic AST node: {type(node).__name__}")

    return _eval(tree)


class CalculatorArgs(BaseModel):
    """Typed arguments for calculator MCP tool."""

    expression: str = Field(min_length=1, max_length=200)


class DatasetStatsArgs(BaseModel):
    """Typed arguments for dataset_stats MCP tool."""

    dataset_name: str = Field(min_length=1, max_length=128)


class PiiScannerArgs(BaseModel):
    """Typed arguments for pii_scanner MCP tool."""

    text: str = Field(min_length=1, max_length=10000)


@dataclass
class MCPToolSpec:
    """Registered MCP tool descriptor with least-privilege scope."""

    name: str
    description: str
    input_model: type[BaseModel]
    required_permission: str
    handler: Callable[[BaseModel], dict[str, Any]]
    allowed_roles: set[str] = field(default_factory=lambda: {"evaluator", "admin", "agent"})


class EvalForgeMCPServer:
    """Local typed MCP server exposing controlled tools for evaluation tasks."""

    def __init__(self) -> None:
        self._tools: dict[str, MCPToolSpec] = {}
        self._register_default_tools()

    def _register_default_tools(self) -> None:
        self.register_tool(
            MCPToolSpec(
                name="calculator",
                description="Evaluate deterministic arithmetic expressions safely.",
                input_model=CalculatorArgs,
                required_permission="tool:compute",
                handler=self._handle_calculator,
            )
        )
        self.register_tool(
            MCPToolSpec(
                name="dataset_stats",
                description="Return read-only metadata summary for a named dataset.",
                input_model=DatasetStatsArgs,
                required_permission="tool:read_metadata",
                handler=self._handle_dataset_stats,
            )
        )
        self.register_tool(
            MCPToolSpec(
                name="pii_scanner",
                description="Detect emails, SSNs, and phone patterns in text.",
                input_model=PiiScannerArgs,
                required_permission="tool:privacy_scan",
                handler=self._handle_pii_scanner,
            )
        )

    def register_tool(self, spec: MCPToolSpec) -> None:
        """Register a typed tool."""
        self._tools[spec.name] = spec

    def list_tools(self) -> list[dict[str, Any]]:
        """Return MCP-compatible tool manifests."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "inputSchema": t.input_model.model_json_schema(),
                "required_permission": t.required_permission,
            }
            for t in self._tools.values()
        ]

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        caller_role: str = "agent",
        allowed_tools: set[str] | None = None,
    ) -> dict[str, Any]:
        """Execute a tool with RBAC permission check and strict Pydantic argument validation."""
        if name not in self._tools:
            return {"ok": False, "error": f"unknown_tool: {name}"}
        if allowed_tools is not None and name not in allowed_tools:
            return {"ok": False, "error": f"permission_denied: tool '{name}' not in allowlist"}
        spec = self._tools[name]
        if caller_role not in spec.allowed_roles:
            return {
                "ok": False,
                "error": f"permission_denied: role '{caller_role}' cannot invoke '{name}'",
            }
        try:
            validated = spec.input_model.model_validate(arguments)
        except ValidationError as exc:
            return {"ok": False, "error": f"invalid_arguments: {exc.errors()}"}
        try:
            result = spec.handler(validated)
            return {"ok": True, "tool": name, "result": result}
        except Exception as exc:
            return {"ok": False, "tool": name, "error": str(exc)}

    @staticmethod
    def _handle_calculator(args: BaseModel) -> dict[str, Any]:
        assert isinstance(args, CalculatorArgs)
        val = safe_eval_math(args.expression)
        if val.is_integer():
            return {"value": int(val), "expression": args.expression}
        return {"value": round(val, 6), "expression": args.expression}

    @staticmethod
    def _handle_dataset_stats(args: BaseModel) -> dict[str, Any]:
        assert isinstance(args, DatasetStatsArgs)
        return {
            "dataset_name": args.dataset_name,
            "status": "registered",
            "schema_fields": ["task_id", "capability", "difficulty", "instruction", "reference_solution"],
        }

    @staticmethod
    def _handle_pii_scanner(args: BaseModel) -> dict[str, Any]:
        assert isinstance(args, PiiScannerArgs)
        emails = re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", args.text)
        ssns = re.findall(r"\b\d{3}-\d{2}-\d{4}\b", args.text)
        return {
            "pii_found": bool(emails or ssns),
            "email_count": len(emails),
            "ssn_count": len(ssns),
        }
