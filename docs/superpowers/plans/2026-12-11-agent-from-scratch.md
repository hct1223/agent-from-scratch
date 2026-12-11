# Python Agent From Scratch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone Python learning repository containing a runnable OpenAI-compatible tool-calling agent, seven progressive lessons, and offline tests.

**Architecture:** A small `AgentRunner` repeatedly exchanges messages with a model, executes registered tools, appends tool results, and stops on a final answer or the configured round limit. Configuration, model access, tool execution, the agent loop, and the CLI are separate modules with narrow interfaces.

**Tech Stack:** Python 3.11, `venv`, `pip`, `openai`, `python-dotenv`, `pytest`

---

## File Structure

| Path | Responsibility |
|---|---|
| `pyproject.toml` | Package metadata, dependencies, CLI entry point, pytest settings |
| `.gitignore` | Exclude secrets, virtual environments, caches, and bytecode |
| `.env.example` | Document required and optional model settings |
| `README.md` | Project overview, then full install, run, test, and course navigation |
| `src/agent_lab/__init__.py` | Public version marker |
| `src/agent_lab/config.py` | Load and validate environment settings without exposing secrets |
| `src/agent_lab/llm.py` | OpenAI-compatible client and normalized model responses |
| `src/agent_lab/tools.py` | Tool registry, calculator, time tool, and sandboxed file reader |
| `src/agent_lab/loop.py` | Multi-round agent execution, error recovery, and message history |
| `src/agent_lab/cli.py` | Interactive terminal shell and command handling |
| `src/agent_lab/__main__.py` | Allow `python -m agent_lab` |
| `sandbox/sample.txt` | Safe sample file for the reading exercise |
| `lessons/01-first-model-call.md` ... `07-testing.md` | Seven self-contained lessons |
| `tests/test_config.py` | Configuration and secret-redaction tests |
| `tests/test_llm.py` | Model response normalization tests |
| `tests/test_tools.py` | Registry and tool safety tests |
| `tests/test_loop.py` | Scripted-model agent loop tests |
| `tests/test_live.py` | Explicitly enabled real-model smoke test |

---

### Task 1: Create the Python package skeleton

**Files:**
- Create: `.gitignore`
- Create: `pyproject.toml`
- Create: `README.md`
- Create: `src/agent_lab/__init__.py`
- Create: `tests/` directory

- [ ] **Step 1: Create the packaging files**

Create `.gitignore`:

```gitignore
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.env
```

Create `pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "agent-from-scratch"
version = "0.1.0"
description = "A small tool-calling agent built for learning"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
  "openai>=1.68,<3",
  "python-dotenv>=1.0,<2",
]

[project.optional-dependencies]
dev = ["pytest>=8,<10"]

[project.scripts]
agent-lab = "agent_lab.cli:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
addopts = "-q"
```

Create `README.md`:

````markdown
# Agent From Scratch

一个用 Python 从零构建的工具调用型智能体学习项目。
````

Create `src/agent_lab/__init__.py`:

```python
"""A deliberately small agent implementation for learning."""

__version__ = "0.1.0"
```

- [ ] **Step 2: Create and activate the virtual environment**

Run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

Expected: installation completes without errors.

- [ ] **Step 3: Verify the package imports**

Run:

```bash
python -c "import agent_lab; print(agent_lab.__version__)"
```

Expected output:

```text
0.1.0
```

- [ ] **Step 4: Commit the skeleton**

```bash
git add .gitignore pyproject.toml README.md src/agent_lab/__init__.py
git commit -m "chore: scaffold agent learning package"
```

---

### Task 2: Implement validated settings

**Files:**
- Create: `tests/test_config.py`
- Create: `src/agent_lab/config.py`

- [ ] **Step 1: Write the failing configuration tests**

Create `tests/test_config.py`:

```python
import pytest

from agent_lab.config import ConfigError, load_settings


def valid_environment() -> dict[str, str]:
    return {
        "AGENT_API_KEY": "secret-value",
        "AGENT_MODEL": "test-model",
        "AGENT_BASE_URL": "https://example.test/v1",
        "AGENT_MAX_ROUNDS": "4",
        "AGENT_TIMEOUT_SECONDS": "12.5",
    }


def test_load_settings_from_environment() -> None:
    settings = load_settings(env_file=None, environ=valid_environment())

    assert settings.api_key == "secret-value"
    assert settings.model == "test-model"
    assert settings.base_url == "https://example.test/v1"
    assert settings.max_rounds == 4
    assert settings.timeout_seconds == 12.5


def test_missing_required_settings_are_reported_together() -> None:
    with pytest.raises(ConfigError, match="AGENT_API_KEY、AGENT_MODEL"):
        load_settings(env_file=None, environ={})


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("AGENT_MAX_ROUNDS", "0"),
        ("AGENT_MAX_ROUNDS", "not-a-number"),
        ("AGENT_TIMEOUT_SECONDS", "-1"),
        ("AGENT_TIMEOUT_SECONDS", "nan"),
    ],
)
def test_invalid_numeric_settings_are_rejected(name: str, value: str) -> None:
    environment = valid_environment()
    environment[name] = value

    with pytest.raises(ConfigError):
        load_settings(env_file=None, environ=environment)


def test_settings_repr_never_contains_api_key() -> None:
    settings = load_settings(env_file=None, environ=valid_environment())

    assert "secret-value" not in repr(settings)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run:

```bash
pytest tests/test_config.py -v
```

Expected: collection fails because `agent_lab.config` does not exist.

- [ ] **Step 3: Implement `config.py`**

Create `src/agent_lab/config.py`:

```python
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from dotenv import load_dotenv


class ConfigError(ValueError):
    """Raised when required model configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    api_key: str = field(repr=False)
    model: str
    base_url: str | None = None
    max_rounds: int = 8
    timeout_seconds: float = 30.0


def _positive_int(raw: str, name: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} 必须是正整数") from exc
    if value <= 0:
        raise ConfigError(f"{name} 必须是正整数")
    return value


def _positive_float(raw: str, name: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} 必须是正数") from exc
    if not math.isfinite(value) or value <= 0:
        raise ConfigError(f"{name} 必须是正数")
    return value


def load_settings(
    env_file: Path | None = Path(".env"),
    environ: Mapping[str, str] | None = None,
) -> Settings:
    if env_file is not None:
        load_dotenv(dotenv_path=env_file, override=False)

    source = os.environ if environ is None else environ
    api_key = source.get("AGENT_API_KEY", "").strip()
    model = source.get("AGENT_MODEL", "").strip()
    missing = [
        name
        for name, value in (
            ("AGENT_API_KEY", api_key),
            ("AGENT_MODEL", model),
        )
        if not value
    ]
    if missing:
        raise ConfigError(f"缺少配置：{'、'.join(missing)}")

    base_url = source.get("AGENT_BASE_URL", "").strip() or None
    max_rounds = _positive_int(
        source.get("AGENT_MAX_ROUNDS", "8"),
        "AGENT_MAX_ROUNDS",
    )
    timeout_seconds = _positive_float(
        source.get("AGENT_TIMEOUT_SECONDS", "30"),
        "AGENT_TIMEOUT_SECONDS",
    )
    return Settings(
        api_key=api_key,
        model=model,
        base_url=base_url,
        max_rounds=max_rounds,
        timeout_seconds=timeout_seconds,
    )
```

- [ ] **Step 4: Run the configuration tests**

Run:

```bash
pytest tests/test_config.py -v
```

Expected: all configuration tests pass.

- [ ] **Step 5: Commit validated settings**

```bash
git add src/agent_lab/config.py tests/test_config.py
git commit -m "feat: validate model configuration"
```

---

### Task 3: Add the OpenAI-compatible model adapter

**Files:**
- Create: `tests/test_llm.py`
- Create: `src/agent_lab/llm.py`

- [ ] **Step 1: Write the failing response-conversion test**

Create `tests/test_llm.py`:

```python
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
```

- [ ] **Step 2: Run the test to verify it fails**

Run:

```bash
pytest tests/test_llm.py -v
```

Expected: collection fails because `agent_lab.llm` does not exist.

- [ ] **Step 3: Implement `llm.py`**

Create `src/agent_lab/llm.py`:

```python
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
```

- [ ] **Step 4: Run the model adapter test**

Run:

```bash
pytest tests/test_llm.py -v
```

Expected: the response-conversion test passes.

- [ ] **Step 5: Commit the model adapter**

```bash
git add src/agent_lab/llm.py tests/test_llm.py
git commit -m "feat: add openai compatible model adapter"
```

---

### Task 4: Implement the tool registry

**Files:**
- Create: `tests/test_tools.py`
- Create: `src/agent_lab/tools.py`

- [ ] **Step 1: Write failing registry tests**

Create `tests/test_tools.py`:

```python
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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run:

```bash
pytest tests/test_tools.py -v
```

Expected: collection fails because `agent_lab.tools` does not exist.

- [ ] **Step 3: Implement the registry foundation**

Create `src/agent_lab/tools.py`:

```python
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


ToolHandler = Callable[[Mapping[str, Any]], Any]


class ToolError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    spec: dict[str, Any]
    handler: ToolHandler


def _error(code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "error": {"code": code, "message": message}}


class ToolRegistry:
    def __init__(self, definitions: Sequence[ToolDefinition]) -> None:
        self._definitions = {item.name: item for item in definitions}

    def specs(self) -> list[dict[str, Any]]:
        return [item.spec for item in self._definitions.values()]

    def execute(self, name: str, arguments: str | Mapping[str, Any]) -> str:
        definition = self._definitions.get(name)
        if definition is None:
            return json.dumps(
                _error("unknown_tool", f"未知工具：{name}"),
                ensure_ascii=False,
            )

        try:
            if isinstance(arguments, str):
                payload = json.loads(arguments)
            else:
                payload = dict(arguments)
            if not isinstance(payload, dict):
                raise ToolError("invalid_arguments", "工具参数必须是 JSON 对象")
            result = definition.handler(payload)
        except json.JSONDecodeError as exc:
            return json.dumps(
                _error("invalid_arguments", "工具参数不是合法 JSON"),
                ensure_ascii=False,
            )
        except ToolError as exc:
            return json.dumps(_error(exc.code, exc.message), ensure_ascii=False)
        except Exception:
            return json.dumps(
                _error("tool_execution_failed", "工具执行失败"),
                ensure_ascii=False,
            )

        return json.dumps({"ok": True, "result": result}, ensure_ascii=False)
```

- [ ] **Step 4: Run the registry tests**

Run:

```bash
pytest tests/test_tools.py -v
```

Expected: all three registry tests pass.

- [ ] **Step 5: Commit the tool registry**

```bash
git add src/agent_lab/tools.py tests/test_tools.py
git commit -m "feat: add validated tool registry"
```

---

### Task 5: Add the safe calculator tool

**Files:**
- Modify: `src/agent_lab/tools.py`
- Modify: `tests/test_tools.py`

- [ ] **Step 1: Add failing calculator tests**

Append to `tests/test_tools.py`:

```python
from pathlib import Path

import pytest

from agent_lab.tools import build_default_registry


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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run:

```bash
pytest tests/test_tools.py -k calculator -v
```

Expected: failure because `build_default_registry` does not exist.

- [ ] **Step 3: Implement the calculator and default registry**

Add these imports at the top of `src/agent_lab/tools.py`:

```python
import ast
import math
from pathlib import Path
```

Append the calculator and registry factory:

```python
def _required_string(arguments: Mapping[str, Any], key: str) -> str:
    value = arguments.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ToolError("invalid_arguments", f"参数 {key} 必须是非空字符串")
    return value


def _number(value: Any) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolError("invalid_expression", "表达式只能包含数字")
    if not math.isfinite(value):
        raise ToolError("invalid_result", "计算结果必须是有限数值")
    return value


def _evaluate_expression(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _evaluate_expression(node.body)
    if isinstance(node, ast.Constant):
        return _number(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate_expression(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left = _evaluate_expression(node.left)
        right = _evaluate_expression(node.right)
        if isinstance(node.op, ast.Add):
            return _number(left + right)
        if isinstance(node.op, ast.Sub):
            return _number(left - right)
        if isinstance(node.op, ast.Mult):
            return _number(left * right)
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ToolError("division_by_zero", "不能除以零")
            return _number(left / right)
        if isinstance(node.op, ast.Mod):
            if right == 0:
                raise ToolError("division_by_zero", "不能对零取模")
            return _number(left % right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 10:
                raise ToolError("invalid_expression", "幂指数绝对值不能超过 10")
            try:
                return _number(left**right)
            except (OverflowError, ValueError) as exc:
                raise ToolError("invalid_result", "幂运算结果无效") from exc
    raise ToolError("invalid_expression", "表达式包含不支持的语法")


def calculator(arguments: Mapping[str, Any]) -> dict[str, Any]:
    expression = _required_string(arguments, "expression").strip()
    if len(expression) > 200:
        raise ToolError("invalid_expression", "表达式不能超过 200 个字符")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError("invalid_expression", "表达式语法错误") from exc
    return {"expression": expression, "value": _evaluate_expression(tree)}


def build_default_registry(sandbox_root: Path | None = None) -> ToolRegistry:
    calculator_spec = {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算只包含数字、括号和基础算术运算符的表达式。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "例如 2*(3+4)。",
                    }
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    }
    return ToolRegistry(
        [ToolDefinition(name="calculator", spec=calculator_spec, handler=calculator)]
    )
```

- [ ] **Step 4: Run the calculator tests**

Run:

```bash
pytest tests/test_tools.py -k calculator -v
```

Expected: all calculator tests pass, including the parametrized unsafe-expression cases.

- [ ] **Step 5: Commit the calculator**

```bash
git add src/agent_lab/tools.py tests/test_tools.py
git commit -m "feat: add safe calculator tool"
```

---

### Task 6: Add the current-time tool

**Files:**
- Modify: `src/agent_lab/tools.py`
- Modify: `tests/test_tools.py`

- [ ] **Step 1: Add failing time-zone tests**

Append to `tests/test_tools.py`:

```python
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
```

- [ ] **Step 2: Run the new tests to verify they fail**

Run:

```bash
pytest tests/test_tools.py -k current_time -v
```

Expected: failures because no `current_time` tool is registered.

- [ ] **Step 3: Implement the time tool**

Add these imports to `src/agent_lab/tools.py`:

```python
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
```

Insert before `build_default_registry`:

```python
def current_time(arguments: Mapping[str, Any]) -> dict[str, str]:
    timezone_name = arguments.get("timezone", "Asia/Shanghai")
    if not isinstance(timezone_name, str) or not timezone_name.strip():
        raise ToolError("invalid_arguments", "时区必须是非空字符串")
    try:
        zone = ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError as exc:
        raise ToolError("invalid_timezone", f"未知时区：{timezone_name}") from exc
    now = datetime.now(zone)
    return {
        "timezone": timezone_name,
        "iso8601": now.isoformat(timespec="seconds"),
    }
```

Add this schema to `build_default_registry` beside `calculator_spec`:

```python
    time_spec = {
        "type": "function",
        "function": {
            "name": "current_time",
            "description": "查询指定 IANA 时区的当前时间。",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "IANA 时区，默认 Asia/Shanghai。",
                        "default": "Asia/Shanghai",
                    }
                },
                "additionalProperties": False,
            },
        },
    }
```

Replace the registry return with:

```python
    return ToolRegistry(
        [
            ToolDefinition(name="calculator", spec=calculator_spec, handler=calculator),
            ToolDefinition(name="current_time", spec=time_spec, handler=current_time),
        ]
    )
```

- [ ] **Step 4: Run the time tests**

Run:

```bash
pytest tests/test_tools.py -k current_time -v
```

Expected: both time tests pass.

- [ ] **Step 5: Commit the time tool**

```bash
git add src/agent_lab/tools.py tests/test_tools.py
git commit -m "feat: add current time tool"
```

---

### Task 7: Add the sandboxed file reader

**Files:**
- Modify: `src/agent_lab/tools.py`
- Modify: `tests/test_tools.py`

- [ ] **Step 1: Add failing file-reader tests**

Append to `tests/test_tools.py`:

```python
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
```

- [ ] **Step 2: Run the file tests to verify they fail**

Run:

```bash
pytest tests/test_tools.py -k read_text_file -v
```

Expected: failures because no file-reading tool is registered.

- [ ] **Step 3: Implement the sandboxed reader**

Add this constant before `build_default_registry`:

```python
MAX_FILE_BYTES = 20 * 1024
```

Modify `build_default_registry` so it captures the selected sandbox root rather than reading from the current working directory:

```python
def build_default_registry(sandbox_root: Path | None = None) -> ToolRegistry:
    selected_root = Path("sandbox") if sandbox_root is None else sandbox_root
    root = selected_root.resolve()

    def sandboxed_reader(arguments: Mapping[str, Any]) -> dict[str, str]:
        relative_path = _required_string(arguments, "path")
        candidate = (root / relative_path).resolve()
        try:
            safe_relative = candidate.relative_to(root)
        except ValueError as exc:
            raise ToolError(
                "path_outside_sandbox",
                "只能读取 sandbox 目录中的文件",
            ) from exc
        if not candidate.is_file():
            raise ToolError(
                "file_not_found",
                f"文件不存在：{safe_relative.as_posix()}",
            )
        if candidate.stat().st_size > MAX_FILE_BYTES:
            raise ToolError("file_too_large", "文件不能超过 20 KB")
        try:
            content = candidate.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError("invalid_text", "文件不是有效的 UTF-8 文本") from exc
        return {"path": safe_relative.as_posix(), "content": content}
```

Add the reader schema:

```python
    file_spec = {
        "type": "function",
        "function": {
            "name": "read_text_file",
            "description": "读取 sandbox 目录中的 UTF-8 文本文件，最大 20 KB。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "相对于 sandbox 的文件路径，例如 sample.txt。",
                    }
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    }
```

Register the reader:

```python
            ToolDefinition(
                name="read_text_file",
                spec=file_spec,
                handler=sandboxed_reader,
            ),
```

- [ ] **Step 4: Run all tool tests**

Run:

```bash
pytest tests/test_tools.py -v
```

Expected: all registry, calculator, time, and file-reader tests pass.

- [ ] **Step 5: Commit the file reader**

```bash
git add src/agent_lab/tools.py tests/test_tools.py
git commit -m "feat: add sandboxed text file reader"
```

---

### Task 8: Implement the basic agent loop

**Files:**
- Create: `tests/test_loop.py`
- Create: `src/agent_lab/loop.py`

- [ ] **Step 1: Write failing loop tests**

Create `tests/test_loop.py`:

```python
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
```

- [ ] **Step 2: Run the loop tests to verify they fail**

Run:

```bash
pytest tests/test_loop.py -v
```

Expected: collection fails because `agent_lab.loop` does not exist.

- [ ] **Step 3: Implement the basic agent loop**

Create `src/agent_lab/loop.py`:

```python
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
                response = self._model.complete(
                    self.messages,
                    self._tools.specs(),
                )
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
                    output = self._tools.execute(call.name, call.arguments)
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
        except Exception:
            self.messages = snapshot
            raise

        raise AgentError("执行失败，请稍后重试")
```

- [ ] **Step 4: Run the basic loop tests**

Run:

```bash
pytest tests/test_loop.py -v
```

Expected: both loop tests pass.

- [ ] **Step 5: Commit the basic loop**

```bash
git add src/agent_lab/loop.py tests/test_loop.py
git commit -m "feat: implement tool calling agent loop"
```

---

### Task 9: Add round limits, multi-tool handling, and recovery

**Files:**
- Modify: `src/agent_lab/loop.py`
- Modify: `tests/test_loop.py`

- [ ] **Step 1: Add failing advanced-loop tests**

Append to `tests/test_loop.py`:

```python
import pytest

from agent_lab.loop import AgentError, truncate_tool_output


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
```

- [ ] **Step 2: Run the advanced tests to verify they fail**

Run:

```bash
pytest tests/test_loop.py -v
```

Expected: failures for missing `truncate_tool_output`, truncation behavior, and round-limit messaging.

- [ ] **Step 3: Implement explicit limits and truncation**

Add below `EventCallback`:

```python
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
```

Wrap model calls and truncate tool output inside `run`:

```python
                try:
                    response = self._model.complete(
                        self.messages,
                        self._tools.specs(),
                    )
                except Exception as exc:
                    raise AgentError(
                        "模型请求失败，请检查网络、接口地址和模型配置"
                    ) from exc
```

Replace the tool-content assignment with:

```python
                    output = truncate_tool_output(
                        self._tools.execute(call.name, call.arguments)
                    )
```

Replace the final generic error with:

```python
        raise AgentError(f"超过最大工具调用轮次：{self._max_rounds}")
```

- [ ] **Step 4: Run all loop tests**

Run:

```bash
pytest tests/test_loop.py -v
```

Expected: all six loop tests pass.

- [ ] **Step 5: Commit loop limits and recovery**

```bash
git add src/agent_lab/loop.py tests/test_loop.py
git commit -m "feat: enforce agent limits and recovery"
```

---

### Task 10: Build the interactive CLI, sample configuration, and live smoke test

**Files:**
- Create: `.env.example`
- Create: `src/agent_lab/cli.py`
- Create: `src/agent_lab/__main__.py`
- Create: `sandbox/sample.txt`
- Create: `tests/test_live.py`

- [ ] **Step 1: Create user-facing configuration and sample data**

Create `.env.example`:

```dotenv
# Required
AGENT_API_KEY=
AGENT_MODEL=

# Optional. Leave empty for the official OpenAI endpoint.
AGENT_BASE_URL=
AGENT_MAX_ROUNDS=8
AGENT_TIMEOUT_SECONDS=30
```

Create `sandbox/sample.txt`:

```text
你好，这里是智能体实验室。
这个文件可以安全地用于练习 read_text_file 工具。
```

- [ ] **Step 2: Implement the CLI**

Create `src/agent_lab/cli.py`:

```python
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
```

Create `src/agent_lab/__main__.py`:

```python
from .cli import main

raise SystemExit(main())
```

- [ ] **Step 3: Add the opt-in real-model smoke test**

Create `tests/test_live.py`:

```python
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
```

- [ ] **Step 4: Verify missing configuration produces a safe message**

Run:

```bash
env -u AGENT_API_KEY -u AGENT_MODEL python -m agent_lab
```

Expected: clear Chinese guidance, process exit code `2`, and no key value printed.

- [ ] **Step 5: Verify the live test is skipped by default**

Run:

```bash
pytest tests/test_live.py -v
```

Expected: `1 skipped`.

- [ ] **Step 6: Verify the CLI imports with test settings**

Run:

```bash
AGENT_API_KEY=test AGENT_MODEL=test-model python -c "from agent_lab.cli import main; assert callable(main)"
```

Expected: no output and exit code `0`.

- [ ] **Step 7: Commit the CLI and live test**

```bash
git add .env.example sandbox/sample.txt src/agent_lab/cli.py src/agent_lab/__main__.py tests/test_live.py
git commit -m "feat: add interactive cli and live smoke test"
```

---

### Task 11: Write the README and seven lesson guides

**Files:**
- Modify: `README.md`
- Create: `lessons/01-first-model-call.md`
- Create: `lessons/02-define-tools.md`
- Create: `lessons/03-read-tool-calls.md`
- Create: `lessons/04-agent-loop.md`
- Create: `lessons/05-cli-and-history.md`
- Create: `lessons/06-errors-and-limits.md`
- Create: `lessons/07-testing.md`

- [ ] **Step 1: Write the repository README**

`README.md` must contain these exact sections and information:

````markdown
# Agent From Scratch

一个用 Python 从零构建的工具调用型智能体。

## 你将学到

- system、user、assistant 和 tool 消息如何协作。
- 模型如何请求执行 JSON Schema 定义的 Python 工具。
- 工具结果如何回到模型，并形成多轮循环。
- 如何限制轮次、截断输出、阻止路径越界和控制 API 费用。
- 如何用假模型测试智能体，而不调用真实接口。

## 环境要求

- Python 3.11 或更高版本。
- OpenAI 兼容 Chat Completions 接口。

## 安装

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
cp .env.example .env
```

填写 `.env`：

```dotenv
AGENT_API_KEY=你的密钥
AGENT_MODEL=服务商提供的模型名
AGENT_BASE_URL=可选的兼容接口地址
```

## 运行

```bash
agent-lab
```

也可以运行：

```bash
python -m agent_lab
```

## 测试

```bash
pytest
```

默认测试完全离线。真实接口只在实际运行 CLI 时访问。

## 课程顺序

1. `lessons/01-first-model-call.md`
2. `lessons/02-define-tools.md`
3. `lessons/03-read-tool-calls.md`
4. `lessons/04-agent-loop.md`
5. `lessons/05-cli-and-history.md`
6. `lessons/06-errors-and-limits.md`
7. `lessons/07-testing.md`

## 代码地图

| 文件 | 作用 |
|---|---|
| `config.py` | 读取和验证模型配置 |
| `llm.py` | 连接模型并规范化响应 |
| `tools.py` | 工具注册、执行和沙箱边界 |
| `loop.py` | 智能体循环、上下文和错误恢复 |
| `cli.py` | 命令行交互 |

## 安全边界

第一版只能读取 `sandbox/` 中的 UTF-8 文本文件，不提供写入、删除或 Shell 命令执行能力。计算器不调用 `eval()`。任何工具输出最多进入上下文 8000 个字符。

## 下一步练习

完成第七课后，可以独立增加天气、字典查询或本地笔记搜索工具。加入网络工具前，应先设计超时、来源引用、内容长度和失败恢复。
````

- [ ] **Step 2: Write Lessons 1–3**

Each lesson file must use this section structure:

```markdown
# 第 N 课：标题

## 学习目标
## 核心概念
## 对应代码
## 运行方式
## 代码导读
## 小练习
## 完成检查
```

Use these exact lesson goals, concepts, commands, and exercises:

**Lesson 1 — 第一次模型调用**

- Goal: send one user message and receive one assistant response.
- Concepts: roles, message history, model name, timeout.
- Read `config.py` and `llm.py`.
- Command: `agent-lab`, then enter `你好，请用一句话介绍你自己。`
- Exercise: set `AGENT_MAX_ROUNDS=1`, explain why a direct answer still succeeds.
- Check: identify where the API key is loaded and why `repr(Settings)` hides it.

**Lesson 2 — 定义工具**

- Goal: understand tool name, description, JSON Schema, and handler.
- Concepts: model-visible schema versus Python implementation.
- Read `tools.py`, especially `build_default_registry`.
- Command: `pytest tests/test_tools.py -k calculator -v`.
- Exercise: change the calculator description and explain why descriptions influence tool selection.
- Check: point out the three parts of a `ToolDefinition`.

**Lesson 3 — 读取工具调用**

- Goal: understand `tool_calls`, `tool_call_id`, and function arguments.
- Concepts: assistant tool requests and matching tool results.
- Read `llm.py`, `assistant_message_from_reply`, and the one-tool test in `tests/test_loop.py`.
- Command: `pytest tests/test_loop.py::test_one_tool_call_then_final_answer -v`.
- Exercise: trace the five messages in the successful test.
- Check: explain why every tool result must carry the matching `tool_call_id`.

- [ ] **Step 3: Write Lessons 4–5**

Use the same section structure and these exact details:

**Lesson 4 — 实现智能体循环**

- Goal: explain the complete model → tool → model loop.
- Concepts: round count, assistant request, tool execution, repeated model call.
- Read `loop.py`, `AgentRunner.run`.
- Command: `pytest tests/test_loop.py::test_multiple_tool_calls_are_returned_in_order -v`.
- Exercise: draw the message sequence for two tool calls in one assistant response.
- Check: explain when the runner returns and when it raises the round-limit error.

**Lesson 5 — 命令行与上下文**

- Goal: observe multi-turn context and clearing behavior.
- Concepts: in-process history, system message persistence, `/clear`.
- Read `cli.py` and `AgentRunner.clear`.
- Command: `agent-lab`, perform two related questions, run `/clear`, then repeat the second question.
- Exercise: compare the answer or behavior before and after clearing.
- Check: explain why the system prompt remains after `/clear`.

- [ ] **Step 4: Write Lessons 6–7**

Use the same section structure and these exact details:

**Lesson 6 — 错误与边界**

- Goal: verify structured tool errors and safe termination.
- Concepts: invalid JSON, invalid expression, path traversal, output truncation, max rounds.
- Read `ToolRegistry.execute`, `truncate_tool_output`, and `AgentRunner.run`.
- Command: `pytest tests/test_tools.py tests/test_loop.py -v`.
- Exercise: call calculator with `__import__('os')` through the CLI and identify the error code.
- Check: explain why errors become tool messages instead of crashing the process.

**Lesson 7 — 测试与扩展**

- Goal: test without paid model calls and add a new safe tool.
- Concepts: fake model, scripted replies, TDD, narrow tool boundaries.
- Read `FakeModel`, `test_tool_error_is_returned_to_model_for_correction`, and `ToolDefinition`.
- Command: `pytest -v`.
- Exercise: add a `word_count` tool that accepts `text` and returns `{"count": len(text)}`. Register it with JSON Schema and add one success test.
- Check: the new tool works through `ToolRegistry.execute` and `pytest` still passes.

- [ ] **Step 5: Commit the course**

```bash
git add README.md lessons
git commit -m "docs: add progressive agent lessons"
```

---

### Task 12: Run complete verification and publish

**Files:**
- Verify: all source, tests, documentation, and configuration

- [ ] **Step 1: Run all offline tests**

Run:

```bash
pytest -v
```

Expected: `29 passed, 1 skipped` with no network access.

- [ ] **Step 2: Verify source syntax**

Run:

```bash
python -m compileall -q src tests
```

Expected: no output and exit code `0`.

- [ ] **Step 3: Verify a clean package install**

Run:

```bash
python -m pip install -e '.[dev]'
agent-lab < /dev/null
```

Expected: installation succeeds. Without `.env`, `agent-lab` prints configuration guidance and exits code `2` without exposing any secret.

- [ ] **Step 4: Run an optional live smoke test**

Only after the learner creates `.env`, run:

```bash
AGENT_RUN_LIVE_TESTS=1 pytest tests/test_live.py -v
```

Expected: `1 passed`, and the request completes through the configured OpenAI-compatible service.

Then run the interactive acceptance:

```bash
agent-lab
```

Enter:

```text
请计算 12*(8+3)，然后告诉我当前上海时间。
```

Expected: status lines show `calculator` and `current_time`; the final answer contains `132` and a Shanghai timestamp.

- [ ] **Step 5: Review the working tree and push**

Run:

```bash
git status --short
git push
```

Expected: `git status --short` prints nothing; `git push` reports the branch is up to date or successfully pushed.

---

## Spec Coverage Review

| Design requirement | Implemented by |
|---|---|
| Independent Git repository and Python 3.11 setup | Existing repository, Tasks 1 and 12 |
| Environment configuration and secret redaction | Task 2 |
| OpenAI-compatible Chat Completions adapter | Task 3 |
| Tool registry and structured errors | Task 4 |
| Safe calculator | Task 5 |
| IANA time-zone tool | Task 6 |
| Sandboxed UTF-8 reader under 20 KB | Task 7 |
| Basic model/tool/model loop | Task 8 |
| Multiple tools, recovery, truncation, max rounds | Task 9 |
| CLI commands and in-process history | Task 10 |
| README, sample file, and seven lessons | Tasks 1, 10, and 11 |
| Offline test suite and live acceptance | Tasks 2–10 and 12 |

## Plan Self-Check

- No task uses placeholders or deferred implementation instructions.
- Function names and signatures used by tests match the implementation tasks.
- Tool error codes are stable and consistent across source and tests.
- The plan keeps V1 within the approved scope: no web, RAG, persistence, multi-agent, or write tools.
- Each task produces a working checkpoint and an independent commit.

