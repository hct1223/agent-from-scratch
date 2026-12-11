import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from agent_lab.llm import (
    ModelResponse,
    ModelToolCall,
    assistant_message_from_reply,
)
from agent_lab.loop import AgentError, AgentRunner, truncate_tool_output
from agent_lab.tools import build_default_registry


def model_reply(
    content: str | None = None,
    calls: Sequence[ModelToolCall] = (),
) -> ModelResponse:
    return ModelResponse(
        content=content,
        tool_calls=tuple(calls),
        assistant_message=assistant_message_from_reply(content, calls),
    )


class FakeModel:
    def __init__(self, responses: Sequence[ModelResponse]) -> None:
        self._responses = iter(responses)
        self.seen_messages: list[list[dict[str, Any]]] = []

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
    ) -> ModelResponse:
        self.seen_messages.append([dict(message) for message in messages])
        return next(self._responses)


def test_direct_answer_finishes_in_one_round(tmp_path: Path) -> None:
    model = FakeModel([model_reply("你好，我是测试智能体。")])
    runner = AgentRunner(
        model=model,
        tools=build_default_registry(tmp_path),
        max_rounds=8,
    )

    result = runner.run("你好")

    assert result.final_text == "你好，我是测试智能体。"
    assert result.rounds == 1
    assert result.tool_calls == 0
    assert runner.messages[-1]["role"] == "assistant"


def test_one_tool_call_then_final_answer(tmp_path: Path) -> None:
    call = ModelToolCall(
        id="call-1",
        name="calculator",
        arguments='{"expression":"2*(3+4)"}',
    )
    model = FakeModel(
        [
            model_reply(calls=(call,)),
            model_reply("答案是 14。"),
        ]
    )
    runner = AgentRunner(
        model=model,
        tools=build_default_registry(tmp_path),
        max_rounds=8,
    )
    events: list[str] = []

    result = runner.run("请计算 2*(3+4)", events.append)

    assert result.final_text == "答案是 14。"
    assert result.rounds == 2
    assert result.tool_calls == 1
    assert any("calculator" in event for event in events)
    tool_messages = [m for m in runner.messages if m["role"] == "tool"]
    assert len(tool_messages) == 1
    payload = json.loads(tool_messages[0]["content"])
    assert payload["ok"] is True
    assert payload["result"]["value"] == 14


def test_multiple_tool_calls_are_returned_in_order(tmp_path: Path) -> None:
    calls = (
        ModelToolCall(
            id="call-1",
            name="calculator",
            arguments='{"expression":"3+5"}',
        ),
        ModelToolCall(
            id="call-2",
            name="current_time",
            arguments='{"timezone":"UTC"}',
        ),
    )
    model = FakeModel([model_reply(calls=calls), model_reply("结果已取得。")])
    runner = AgentRunner(
        model=model,
        tools=build_default_registry(tmp_path),
        max_rounds=8,
    )

    result = runner.run("计算并看时间")

    assert result.tool_calls == 2
    tool_messages = [m for m in runner.messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["call-1", "call-2"]
    assert json.loads(tool_messages[1]["content"])["ok"] is True


def test_tool_error_is_returned_to_model_for_correction(tmp_path: Path) -> None:
    bad_call = ModelToolCall(
        id="call-bad",
        name="calculator",
        arguments='{"expression":"2 +"}',
    )
    fixed_call = ModelToolCall(
        id="call-fixed",
        name="calculator",
        arguments='{"expression":"2 + 3"}',
    )
    model = FakeModel(
        [
            model_reply(calls=(bad_call,)),
            model_reply(calls=(fixed_call,)),
            model_reply("修正后结果是 5。"),
        ]
    )
    runner = AgentRunner(
        model=model,
        tools=build_default_registry(tmp_path),
        max_rounds=8,
    )

    result = runner.run("计算")

    assert result.final_text == "修正后结果是 5。"
    tool_messages = [m for m in runner.messages if m["role"] == "tool"]
    first = json.loads(tool_messages[0]["content"])
    second = json.loads(tool_messages[1]["content"])
    assert first["ok"] is False
    assert second["ok"] is True


def test_round_limit_rolls_back_partial_turn(tmp_path: Path) -> None:
    endless = ModelToolCall(
        id="call-1",
        name="current_time",
        arguments="{}",
    )
    model = FakeModel([model_reply(calls=(endless,)) for _ in range(2)])
    runner = AgentRunner(
        model=model,
        tools=build_default_registry(tmp_path),
        max_rounds=2,
    )

    with pytest.raises(AgentError, match="轮次"):
        runner.run("循环")

    assert len(runner.messages) == 1
    assert runner.messages[0]["role"] == "system"


def test_tool_output_is_truncated_to_8000_characters() -> None:
    output = truncate_tool_output("x" * 9000)

    assert len(output) == 8000
    assert output.endswith("工具输出已截断]")
