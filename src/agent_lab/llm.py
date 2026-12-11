from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

from openai import OpenAI

from .config import Settings


@dataclass(frozen=True)
class ModelToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ModelResponse:
    content: str | None
    tool_calls: tuple[ModelToolCall, ...]
    assistant_message: dict[str, Any]


class ModelClient(Protocol):
    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
    ) -> ModelResponse:
        """Return one normalized assistant response."""


def assistant_message_from_reply(
    content: str | None,
    tool_calls: Sequence[ModelToolCall],
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": call.arguments,
                },
            }
            for call in tool_calls
        ]
    return message


class OpenAIChatClient:
    def __init__(self, settings: Settings) -> None:
        options: dict[str, Any] = {
            "api_key": settings.api_key,
            "timeout": settings.timeout_seconds,
        }
        if settings.base_url:
            options["base_url"] = settings.base_url
        self._client = OpenAI(**options)
        self._model = settings.model

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
    ) -> ModelResponse:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=list(messages),
            tools=list(tools),
            tool_choice="auto",
        )
        reply = response.choices[0].message
        calls = tuple(
            ModelToolCall(
                id=call.id,
                name=call.function.name,
                arguments=call.function.arguments or "{}",
            )
            for call in (reply.tool_calls or ())
        )
        return ModelResponse(
            content=reply.content,
            tool_calls=calls,
            assistant_message=assistant_message_from_reply(reply.content, calls),
        )
