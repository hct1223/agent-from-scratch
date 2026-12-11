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


def test_read_text_file_reads_inside_sandbox(tmp_path: Path) -> None:
    (tmp_path / "sample.txt").write_text("智能体实验室", encoding="utf-8")
    registry = build_default_registry(tmp_path)

    result = registry_result(
        registry.execute("read_text_file", '{"path":"sample.txt"}')
    )

    assert result["ok"] is True
    assert result["result"]["content"] == "智能体实验室"
    assert result["result"]["path"] == "sample.txt"


def test_read_text_file_blocks_parent_traversal(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("do not read", encoding="utf-8")
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    registry = build_default_registry(sandbox)

    result = registry_result(
        registry.execute("read_text_file", '{"path":"../outside.txt"}')
    )

    assert result["ok"] is False
    assert result["error"]["code"] == "path_outside_sandbox"


def test_read_text_file_rejects_files_over_20kb(tmp_path: Path) -> None:
    (tmp_path / "large.txt").write_bytes(b"a" * (20 * 1024 + 1))
    registry = build_default_registry(tmp_path)

    result = registry_result(
        registry.execute("read_text_file", '{"path":"large.txt"}')
    )

    assert result["ok"] is False
    assert result["error"]["code"] == "file_too_large"


def test_read_text_file_rejects_non_utf8_text(tmp_path: Path) -> None:
    (tmp_path / "binary.txt").write_bytes(b"\xff\xfe\x00\x00")
    registry = build_default_registry(tmp_path)

    result = registry_result(
        registry.execute("read_text_file", '{"path":"binary.txt"}')
    )

    assert result["ok"] is False
    assert result["error"]["code"] == "invalid_text"
