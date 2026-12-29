"""Explicit, bounded tools for the local agent."""

from __future__ import annotations

import ast
import json
import math
import operator
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_IGNORED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".aws",
    ".ssh",
    "secrets",
}
_SENSITIVE_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".keystore", ".jks"}
_MAX_TOOL_RESULT_CHARS = 16_000
_MAX_SEARCH_FILE_BYTES = 1_000_000
_MAX_SEARCH_FILES = 20_000
_MAX_SEARCH_TOTAL_BYTES = 100_000_000
_MAX_SEARCH_DIRECTORIES = 10_000


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]


class ToolRegistry:
    """Registry for explicitly approved local agent tools."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: Callable[[dict[str, Any]], Any],
    ) -> None:
        if not isinstance(name, str) or not _TOOL_NAME.fullmatch(name):
            raise ValueError("tool name must be 1-64 letters, digits, '_' or '-'")
        if name in self._tools:
            raise ValueError(f"tool {name!r} is already registered")
        if not isinstance(description, str) or not description.strip():
            raise ValueError("tool description must be non-empty")
        if not isinstance(parameters, dict) or parameters.get("type") != "object":
            raise ValueError("tool parameters must be a JSON Schema object")
        if not callable(handler):
            raise TypeError("tool handler must be callable")
        try:
            schema = json.loads(json.dumps(parameters, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError("tool parameters must be finite JSON data") from exc
        self._tools[name] = Tool(name, description, schema, handler)

    def api_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self._tools.values()
        ]

    @staticmethod
    def _validate_arguments(schema: dict[str, Any], value: Any, path: str) -> None:
        expected = schema.get("type")
        matches = {
            "object": isinstance(value, dict),
            "array": isinstance(value, list),
            "string": isinstance(value, str),
            "integer": type(value) is int,
            "number": type(value) in (int, float),
            "boolean": type(value) is bool,
            "null": value is None,
        }
        if expected is not None:
            expected_types = [expected] if isinstance(expected, str) else expected
            if not isinstance(expected_types, list) or any(
                not isinstance(item, str) or item not in matches for item in expected_types
            ):
                raise ValueError("tool schema contains an unsupported type")
            if not any(matches[item] for item in expected_types):
                raise ValueError(f"{path} must be {' or '.join(expected_types)}")
        if (
            "number" in (expected if isinstance(expected, list) else [expected])
            and isinstance(value, float)
            and not math.isfinite(value)
        ):
            raise ValueError(f"{path} must be finite")
        if "enum" in schema and value not in schema["enum"]:
            raise ValueError(f"{path} must be one of the declared enum values")
        if type(value) in (int, float):
            for keyword, predicate in (
                ("minimum", lambda bound: value >= bound),
                ("maximum", lambda bound: value <= bound),
                ("exclusiveMinimum", lambda bound: value > bound),
                ("exclusiveMaximum", lambda bound: value < bound),
            ):
                if keyword in schema and not predicate(schema[keyword]):
                    raise ValueError(f"{path} violates {keyword}")
        if isinstance(value, (str, list)):
            for keyword, predicate in (
                ("minLength" if isinstance(value, str) else "minItems",
                 lambda bound: len(value) >= bound),
                ("maxLength" if isinstance(value, str) else "maxItems",
                 lambda bound: len(value) <= bound),
            ):
                if keyword in schema and not predicate(schema[keyword]):
                    raise ValueError(f"{path} violates {keyword}")
        if isinstance(value, dict):
            properties = schema.get("properties", {})
            required = schema.get("required", [])
            if not isinstance(properties, dict) or not isinstance(required, list):
                raise ValueError("tool schema has invalid object properties or required fields")
            if any(not isinstance(name, str) for name in required):
                raise ValueError("tool schema required field names must be strings")
            missing = [name for name in required if name not in value]
            if missing:
                raise ValueError(f"{path} is missing required fields: {', '.join(missing)}")
            additional = schema.get("additionalProperties", True)
            for name, child in value.items():
                child_schema = properties.get(name)
                if child_schema is None:
                    if additional is False:
                        raise ValueError(f"{path} contains unexpected field {name!r}")
                    if isinstance(additional, dict):
                        child_schema = additional
                if isinstance(child_schema, dict):
                    ToolRegistry._validate_arguments(child_schema, child, f"{path}.{name}")
        if isinstance(value, list) and isinstance(schema.get("items"), dict):
            for index, item in enumerate(value):
                ToolRegistry._validate_arguments(
                    schema["items"], item, f"{path}[{index}]"
                )

    def invoke(self, name: str, arguments: dict[str, Any]) -> str:
        tool = self._tools.get(name)
        if tool is None:
            raise KeyError(f"tool {name!r} is not registered")
        if not isinstance(arguments, dict):
            raise ValueError("tool arguments must be a JSON object")
        self._validate_arguments(tool.parameters, arguments, "arguments")
        result = tool.handler(arguments)
        if isinstance(result, str):
            output = result
        else:
            try:
                output = json.dumps(
                    result, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                )
            except (TypeError, ValueError) as exc:
                raise ValueError("tool result must be JSON-serializable") from exc
        if len(output) > _MAX_TOOL_RESULT_CHARS:
            raise ValueError("tool result exceeds the 16000-character limit")
        return output


def _calculate(expression: str) -> int | float:
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 512:
        raise ValueError("expression must be 1-512 characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("invalid arithmetic expression") from exc
    if len(list(ast.walk(tree))) > 64:
        raise ValueError("expression is too complex")

    binary_ops: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }
    unary_ops: dict[type[ast.unaryop], Callable[[Any], Any]] = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    def visit(node: ast.AST, depth: int = 0) -> int | float:
        if depth > 24:
            raise ValueError("expression is too deeply nested")
        if isinstance(node, ast.Expression):
            return visit(node.body, depth + 1)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.UnaryOp) and type(node.op) in unary_ops:
            value = unary_ops[type(node.op)](visit(node.operand, depth + 1))
        elif isinstance(node, ast.BinOp) and type(node.op) in binary_ops:
            left = visit(node.left, depth + 1)
            right = visit(node.right, depth + 1)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent magnitude must not exceed 100")
            value = binary_ops[type(node.op)](left, right)
        else:
            raise ValueError("only numeric constants and arithmetic operators are allowed")
        if not isinstance(value, (int, float)) or abs(value) > 1e100:
            raise ValueError("result is outside the supported numeric range")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("result must be finite")
        return value

    return visit(tree)


def _project_search(root: Path, arguments: dict[str, Any]) -> dict[str, Any]:
    query = arguments.get("query")
    max_results = arguments.get("max_results", 20)
    if not isinstance(query, str) or not query or len(query) > 256:
        raise ValueError("query must be a non-empty string of at most 256 characters")
    if type(max_results) is not int or not 1 <= max_results <= 100:
        raise ValueError("max_results must be an integer from 1 to 100")

    needle = query.casefold()
    matches: list[dict[str, Any]] = []
    warnings: list[dict[str, str]] = []
    files_scanned = 0
    bytes_scanned = 0
    directories_scanned = 0

    def record_walk_error(error: OSError) -> None:
        if len(warnings) < 50:
            warnings.append(
                {
                    "path": Path(error.filename).name if error.filename else ".",
                    "error": error.strerror or "directory could not be read",
                }
            )

    for current, dirs, files in os.walk(root, followlinks=False, onerror=record_walk_error):
        directories_scanned += 1
        if directories_scanned > _MAX_SEARCH_DIRECTORIES:
            warnings.append(
                {"path": ".", "error": "search stopped after 10000 directories"}
            )
            return {"matches": matches, "warnings": warnings}
        current_path = Path(current)
        dirs[:] = [
            name
            for name in dirs
            if name.casefold() not in _IGNORED_DIRS
            and not (current_path / name).is_symlink()
        ]
        for filename in files:
            path = current_path / filename
            lowered_name = filename.casefold()
            if (
                path.is_symlink()
                or lowered_name == ".env"
                or lowered_name.startswith(".env.")
                or lowered_name in {"credentials", "id_rsa", "id_ed25519"}
                or "secret" in lowered_name
                or "credential" in lowered_name
                or re.search(
                    r"(^|[._-])(?:api|access|refresh|auth)?token($|[._-])",
                    lowered_name,
                )
                or path.suffix.casefold() in _SENSITIVE_SUFFIXES
            ):
                continue
            files_scanned += 1
            if files_scanned > _MAX_SEARCH_FILES:
                warnings.append(
                    {"path": ".", "error": "search stopped after 20000 files"}
                )
                return {"matches": matches, "warnings": warnings}
            try:
                resolved_path = path.resolve(strict=True)
                try:
                    resolved_path.relative_to(root)
                except ValueError:
                    continue
                file_size = resolved_path.stat().st_size
                if file_size > _MAX_SEARCH_FILE_BYTES:
                    continue
                if bytes_scanned + file_size > _MAX_SEARCH_TOTAL_BYTES:
                    warnings.append(
                        {"path": ".", "error": "search stopped after 100 MB of file data"}
                    )
                    return {"matches": matches, "warnings": warnings}
                bytes_scanned += file_size
                with resolved_path.open("r", encoding="utf-8") as stream:
                    for line_number, line in enumerate(stream, start=1):
                        if needle in line.casefold():
                            matches.append(
                                {
                                    "path": path.relative_to(root).as_posix(),
                                    "line": line_number,
                                    "text": line.rstrip("\r\n")[:240],
                                }
                            )
                            if len(matches) >= max_results:
                                return {"matches": matches, "warnings": warnings}
            except (OSError, UnicodeError) as exc:
                if len(warnings) < 50:
                    warnings.append(
                        {
                            "path": path.relative_to(root).as_posix(),
                            "error": exc.strerror or type(exc).__name__,
                        }
                    )
    return {"matches": matches, "warnings": warnings}


def create_default_registry(project_root: str | os.PathLike[str]) -> ToolRegistry:
    """Create the built-in calculator and read-only project search tools."""
    root = Path(project_root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    registry = ToolRegistry()
    registry.register(
        "calculator",
        "Evaluate a numeric arithmetic expression without variables or code execution.",
        {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
            "additionalProperties": False,
        },
        lambda args: _calculate(args.get("expression")),
    )
    registry.register(
        "project_search",
        "Search text files under the configured project root. This tool is read-only.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer", "minimum": 1, "maximum": 100},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        lambda args: _project_search(root, args),
    )
    return registry


def load_tool_plugin(module_name: str, registry: ToolRegistry) -> None:
    """Load a trusted Python module that exports ``register_tools(registry)``."""
    if not isinstance(module_name, str) or not module_name:
        raise ValueError("tool plugin module name must be non-empty")
    from importlib import import_module

    module = import_module(module_name)
    register = getattr(module, "register_tools", None)
    if not callable(register):
        raise ValueError(f"tool plugin {module_name!r} has no register_tools(registry)")
    register(registry)
