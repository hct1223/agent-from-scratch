from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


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
