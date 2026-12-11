import os

import pytest

from agent_lab.config import ConfigError, load_settings
from agent_lab.llm import OpenAIChatClient
from agent_lab.loop import AgentRunner
from agent_lab.tools import build_default_registry


@pytest.mark.skipif(
    os.getenv("AGENT_RUN_LIVE_TESTS") != "1",
    reason="set AGENT_RUN_LIVE_TESTS=1 to call a real model",
)
def test_live_model_can_produce_a_final_answer() -> None:
    try:
        settings = load_settings()
    except ConfigError as exc:
        pytest.skip(f"live model settings unavailable: {exc}")

    runner = AgentRunner(
        model=OpenAIChatClient(settings),
        tools=build_default_registry(),
        max_rounds=settings.max_rounds,
    )
    result = runner.run("请只计算 2+2，并在最终回答中包含数字结果。")

    assert "4" in result.final_text
