import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from agent_lab.tools import ToolDefinition, ToolRegistry, build_default_registry


def registry_result(raw: str) -> dict[str, Any]:
    return json.loads(raw)


def echo_handler(arguments: Mapping[str, Any]) -> dict[str, str]:
    return {"echo": str(arguments["text"])}


def make_echo_registry() -> ToolRegistry:
    spec = {
        "type": "function",
        "function": {
            "name": "echo",
            "description": "Return the supplied text.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            },
        },
    }
    return ToolRegistry(
        [ToolDefinition(name="echo", spec=spec, handler=echo_handler)]
    )


def test_registry_executes_a_known_tool() -> None:
    result = registry_result(
        make_echo_registry().execute("echo", '{"text":"hello"}')
    )

    assert result == {"ok": True, "result": {"echo": "hello"}}


def test_registry_returns_a_structured_error_for_invalid_json() -> None:
    result = registry_result(make_echo_registry().execute("echo", "{"))

    assert result["ok"] is False
    assert result["error"]["code"] == "invalid_arguments"


def test_registry_returns_a_structured_error_for_unknown_tool() -> None:
    result = registry_result(make_echo_registry().execute("missing", "{}"))

    assert result["ok"] is False
    assert result["error"]["code"] == "unknown_tool"


def test_calculator_evaluates_arithmetic(tmp_path: Path) -> None:
    registry = build_default_registry(tmp_path)
    result = registry_result(
        registry.execute("calculator", '{"expression":"2*(3+4)"}')
    )

    assert result["ok"] is True
    assert result["result"]["value"] == 14


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').getcwd()",
        "name",
        "2**100",
        "2 +",
    ],
)
def test_calculator_rejects_unsafe_or_invalid_input(
    expression: str,
    tmp_path: Path,
) -> None:
    registry = build_default_registry(tmp_path)
    result = registry_result(
        registry.execute("calculator", {"expression": expression})
    )

    assert result["ok"] is False
    assert result["error"]["code"] in {"invalid_expression", "invalid_result"}


def test_calculator_reports_division_by_zero(tmp_path: Path) -> None:
    registry = build_default_registry(tmp_path)
    result = registry_result(
        registry.execute("calculator", '{"expression":"1/0"}')
    )

    assert result["ok"] is False
    assert result["error"]["code"] == "division_by_zero"


def test_current_time_uses_shanghai_by_default(tmp_path: Path) -> None:
    registry = build_default_registry(tmp_path)
    result = registry_result(registry.execute("current_time", "{}"))

    assert result["ok"] is True
    assert result["result"]["timezone"] == "Asia/Shanghai"
    assert result["result"]["iso8601"].endswith("+08:00")


def test_current_time_rejects_unknown_timezone(tmp_path: Path) -> None:
    registry = build_default_registry(tmp_path)
    result = registry_result(
        registry.execute("current_time", '{"timezone":"Mars/Olympus"}')
    )

    assert result["ok"] is False
    assert result["error"]["code"] == "invalid_timezone"
