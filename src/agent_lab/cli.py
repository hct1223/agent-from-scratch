from __future__ import annotations

from .config import ConfigError, load_settings
from .llm import OpenAIChatClient
from .loop import AgentError, AgentRunner
from .tools import build_default_registry


HELP_TEXT = """可用命令：
/help   显示帮助
/clear  清空当前上下文
/exit   退出
"""


def main() -> int:
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"配置错误：{exc}")
        print("请复制 .env.example 为 .env，并填写 AGENT_API_KEY 与 AGENT_MODEL。")
        return 2

    runner = AgentRunner(
        model=OpenAIChatClient(settings),
        tools=build_default_registry(),
        max_rounds=settings.max_rounds,
    )
    print("智能体实验室已启动。输入 /help 查看命令。")

    while True:
        try:
            user_text = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            return 0

        if not user_text:
            continue
        if user_text == "/exit":
            print("已退出。")
            return 0
        if user_text == "/clear":
            runner.clear()
            print("上下文已清空。")
            continue
        if user_text == "/help":
            print(HELP_TEXT)
            continue

        try:
            result = runner.run(
                user_text,
                on_event=lambda event: print(f"[状态] {event}"),
            )
        except AgentError as exc:
            print(f"智能体错误：{exc}")
            continue

        print(f"智能体> {result.final_text}")


if __name__ == "__main__":
    raise SystemExit(main())
