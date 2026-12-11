from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .llm import ModelClient
from .tools import ToolRegistry


SYSTEM_PROMPT = """你是一个重视事实和边界的智能体。
需要计算、查询时间或读取 sandbox 文件时，请调用提供的工具。
只能根据工具结果陈述事实，不要编造工具输出。
工具失败时可以根据错误信息修正参数；无法完成时请明确说明。
"""

EventCallback = Callable[[str], None]
MAX_TOOL_OUTPUT_CHARS = 8000


def truncate_tool_output(
    output: str,
    limit: int = MAX_TOOL_OUTPUT_CHARS,
) -> str:
    if len(output) <= limit:
        return output
    marker = "\n...[工具输出已截断]"
    if len(marker) >= limit:
        return marker[:limit]
    return output[: limit - len(marker)] + marker


class AgentError(RuntimeError):
    """Raised when an agent turn cannot produce a valid final answer."""


@dataclass(frozen=True)
class AgentResult:
    final_text: str
    rounds: int
    tool_calls: int


class AgentRunner:
    def __init__(
        self,
        model: ModelClient,
        tools: ToolRegistry,
        max_rounds: int = 8,
    ) -> None:
        self._model = model
        self._tools = tools
        self._max_rounds = max_rounds
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

    def clear(self) -> None:
        self.messages = [self.messages[0]]

    def run(
        self,
        user_text: str,
        on_event: EventCallback | None = None,
    ) -> AgentResult:
        snapshot = [dict(message) for message in self.messages]
        self.messages.append({"role": "user", "content": user_text})
        tool_call_count = 0

        try:
            for round_number in range(1, self._max_rounds + 1):
                if on_event:
                    on_event("正在思考")
                try:
                    response = self._model.complete(
                        self.messages,
                        self._tools.specs(),
                    )
                except Exception as exc:
                    raise AgentError(
                        "模型请求失败，请检查网络、接口地址和模型配置"
                    ) from exc
                self.messages.append(response.assistant_message)

                if not response.tool_calls:
                    final_text = (response.content or "").strip()
                    if not final_text:
                        raise AgentError("模型没有返回文本或工具调用")
                    return AgentResult(
                        final_text=final_text,
                        rounds=round_number,
                        tool_calls=tool_call_count,
                    )

                for call in response.tool_calls:
                    if on_event:
                        on_event(f"正在调用工具：{call.name}")
                    output = truncate_tool_output(
                        self._tools.execute(call.name, call.arguments)
                    )
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": output,
                        }
                    )
                    tool_call_count += 1
                    if on_event:
                        on_event(f"工具完成：{call.name}")
            raise AgentError(f"超过最大工具调用轮次：{self._max_rounds}")
        except Exception:
            self.messages = snapshot
            raise
