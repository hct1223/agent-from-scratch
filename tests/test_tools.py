import json
from collections.abc import Mapping
from typing import Any

from agent_lab.tools import ToolDefinition, ToolRegistry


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
