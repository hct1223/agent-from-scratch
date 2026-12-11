from __future__ import annotations

import ast
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


ToolHandler = Callable[[Mapping[str, Any]], Any]


class ToolError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    spec: dict[str, Any]
    handler: ToolHandler


def _error(code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "error": {"code": code, "message": message}}


class ToolRegistry:
    def __init__(self, definitions: Sequence[ToolDefinition]) -> None:
        self._definitions = {item.name: item for item in definitions}

    def specs(self) -> list[dict[str, Any]]:
        return [item.spec for item in self._definitions.values()]

    def execute(self, name: str, arguments: str | Mapping[str, Any]) -> str:
        definition = self._definitions.get(name)
        if definition is None:
            return json.dumps(
                _error("unknown_tool", f"未知工具：{name}"),
                ensure_ascii=False,
            )

        try:
            if isinstance(arguments, str):
                payload = json.loads(arguments)
            else:
                payload = dict(arguments)
            if not isinstance(payload, dict):
                raise ToolError("invalid_arguments", "工具参数必须是 JSON 对象")
            result = definition.handler(payload)
        except json.JSONDecodeError:
            return json.dumps(
                _error("invalid_arguments", "工具参数不是合法 JSON"),
                ensure_ascii=False,
            )
        except ToolError as exc:
            return json.dumps(_error(exc.code, exc.message), ensure_ascii=False)
        except Exception:
            return json.dumps(
                _error("tool_execution_failed", "工具执行失败"),
                ensure_ascii=False,
            )

        return json.dumps({"ok": True, "result": result}, ensure_ascii=False)


def _required_string(arguments: Mapping[str, Any], key: str) -> str:
    value = arguments.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ToolError("invalid_arguments", f"参数 {key} 必须是非空字符串")
    return value


def _number(value: Any) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolError("invalid_expression", "表达式只能包含数字")
    if not math.isfinite(value):
        raise ToolError("invalid_result", "计算结果必须是有限数值")
    return value


def _evaluate_expression(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _evaluate_expression(node.body)
    if isinstance(node, ast.Constant):
        return _number(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate_expression(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left = _evaluate_expression(node.left)
        right = _evaluate_expression(node.right)
        if isinstance(node.op, ast.Add):
            return _number(left + right)
        if isinstance(node.op, ast.Sub):
            return _number(left - right)
        if isinstance(node.op, ast.Mult):
            return _number(left * right)
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ToolError("division_by_zero", "不能除以零")
            return _number(left / right)
        if isinstance(node.op, ast.Mod):
            if right == 0:
                raise ToolError("division_by_zero", "不能对零取模")
            return _number(left % right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 10:
                raise ToolError("invalid_expression", "幂指数绝对值不能超过 10")
            try:
                return _number(left**right)
            except (OverflowError, ValueError) as exc:
                raise ToolError("invalid_result", "幂运算结果无效") from exc
    raise ToolError("invalid_expression", "表达式包含不支持的语法")


def calculator(arguments: Mapping[str, Any]) -> dict[str, Any]:
    expression = _required_string(arguments, "expression").strip()
    if len(expression) > 200:
        raise ToolError("invalid_expression", "表达式不能超过 200 个字符")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError("invalid_expression", "表达式语法错误") from exc
    return {"expression": expression, "value": _evaluate_expression(tree)}


def current_time(arguments: Mapping[str, Any]) -> dict[str, str]:
    timezone_name = arguments.get("timezone", "Asia/Shanghai")
    if not isinstance(timezone_name, str) or not timezone_name.strip():
        raise ToolError("invalid_arguments", "时区必须是非空字符串")
    try:
        zone = ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError as exc:
        raise ToolError("invalid_timezone", f"未知时区：{timezone_name}") from exc
    now = datetime.now(zone)
    return {
        "timezone": timezone_name,
        "iso8601": now.isoformat(timespec="seconds"),
    }


MAX_FILE_BYTES = 20 * 1024


def build_default_registry(sandbox_root: Path | None = None) -> ToolRegistry:
    selected_root = Path("sandbox") if sandbox_root is None else sandbox_root
    root = selected_root.resolve()

    def sandboxed_reader(arguments: Mapping[str, Any]) -> dict[str, str]:
        relative_path = _required_string(arguments, "path")
        candidate = (root / relative_path).resolve()
        try:
            safe_relative = candidate.relative_to(root)
        except ValueError as exc:
            raise ToolError(
                "path_outside_sandbox",
                "只能读取 sandbox 目录中的文件",
            ) from exc
        if not candidate.is_file():
            raise ToolError(
                "file_not_found",
                f"文件不存在：{safe_relative.as_posix()}",
            )
        if candidate.stat().st_size > MAX_FILE_BYTES:
            raise ToolError("file_too_large", "文件不能超过 20 KB")
        try:
            content = candidate.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError("invalid_text", "文件不是有效的 UTF-8 文本") from exc
        return {"path": safe_relative.as_posix(), "content": content}

    calculator_spec = {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算只包含数字、括号和基础算术运算符的表达式。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "例如 2*(3+4)。",
                    }
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    }
    time_spec = {
        "type": "function",
        "function": {
            "name": "current_time",
            "description": "查询指定 IANA 时区的当前时间。",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "IANA 时区，默认 Asia/Shanghai。",
                        "default": "Asia/Shanghai",
                    }
                },
                "additionalProperties": False,
            },
        },
    }
    file_spec = {
        "type": "function",
        "function": {
            "name": "read_text_file",
            "description": "读取 sandbox 目录中的 UTF-8 文本文件，最大 20 KB。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "相对于 sandbox 的文件路径，例如 sample.txt。",
                    }
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    }
    return ToolRegistry(
        [
            ToolDefinition(name="calculator", spec=calculator_spec, handler=calculator),
            ToolDefinition(name="current_time", spec=time_spec, handler=current_time),
            ToolDefinition(
                name="read_text_file",
                spec=file_spec,
                handler=sandboxed_reader,
            ),
        ]
    )
