import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agent_lab.llm import (
    ModelResponse,
    ModelToolCall,
    assistant_message_from_reply,
)
from agent_lab.loop import AgentRunner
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
