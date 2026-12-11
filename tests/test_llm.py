from agent_lab.llm import ModelToolCall, assistant_message_from_reply


def test_assistant_message_preserves_tool_calls() -> None:
    call = ModelToolCall(
        id="call-1",
        name="calculator",
        arguments='{"expression":"2+2"}',
    )

    message = assistant_message_from_reply(None, (call,))

    assert message == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {
                    "name": "calculator",
                    "arguments": '{"expression":"2+2"}',
                },
            }
        ],
    }
