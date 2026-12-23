# Agent From Scratch

一个用 Python 从零构建的工具调用型智能体学习项目。它刻意保持小而透明：没有框架魔法，能直接看到模型、工具和循环之间的每一次消息交换。

## 你将学到

- `system`、`user`、`assistant` 和 `tool` 消息如何协作。
- 模型如何通过 JSON Schema 请求执行 Python 工具。
- 工具结果如何回到模型并形成多轮循环。
- 如何限制轮次、截断输出、阻止路径越界并控制 API 费用。
- 如何用假模型测试智能体，而不产生真实接口费用。

## 工作方式

```text
用户输入
   │
   ▼
AgentRunner ──► 模型
   ▲             │
   │             ├── 最终文本 ──► 输出
   │             │
   │             └── tool_calls
   │                    │
   └──── tool 消息 ◄── ToolRegistry
                         │
                         ├── calculator
                         ├── current_time
                         └── read_text_file
```

智能体每次只增加一个阶段的能力，最终代码仍然保持五个清晰模块：配置、模型、工具、循环和命令行。

## 环境要求

- Python 3.11 或更高版本。
- 一个兼容 OpenAI Chat Completions 接口的模型服务。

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

配置说明：

| 变量 | 必需 | 默认值 | 作用 |
|---|---|---|---|
| `AGENT_API_KEY` | 是 | 无 | 模型服务密钥 |
| `AGENT_MODEL` | 是 | 无 | 要调用的模型标识 |
| `AGENT_BASE_URL` | 否 | 官方地址 | OpenAI 兼容接口根地址 |
| `AGENT_MAX_ROUNDS` | 否 | `8` | 单次任务最多模型轮次 |
| `AGENT_TIMEOUT_SECONDS` | 否 | `30` | 单次模型请求超时 |

`.env` 已被 `.gitignore` 排除。不要把密钥写进源码、截图或提交记录。

## 运行

```bash
agent-lab
```

也可以运行：

```bash
python -m agent_lab
```

CLI 支持：

| 输入 | 行为 |
|---|---|
| 普通文本 | 发起一次智能体任务 |
| `/help` | 显示命令 |
| `/clear` | 保留系统提示，清空对话上下文 |
| `/exit` | 退出 |

可以依次尝试：

```text
请计算 12*(8+3)
现在上海几点？
读取 sandbox/sample.txt
请计算 99*9，然后读取 sample.txt，并分别告诉我结果。
```

## 测试

```bash
pytest
```

默认测试完全离线，使用脚本化假模型模拟“直接回答、工具调用、错误修正和轮次耗尽”，不会调用真实接口。

真实模型测试默认跳过，只有显式启用时才运行：

```bash
AGENT_RUN_LIVE_TESTS=1 pytest tests/test_live.py -v
```

## 七节课程

1. [第一次模型调用](lessons/01-first-model-call.md)
2. [定义工具](lessons/02-define-tools.md)
3. [读取工具调用](lessons/03-read-tool-calls.md)
4. [实现智能体循环](lessons/04-agent-loop.md)
5. [命令行与上下文](lessons/05-cli-and-history.md)
6. [错误与边界](lessons/06-errors-and-limits.md)
7. [测试与扩展](lessons/07-testing.md)

建议按顺序学习。每节课都对应现有代码、一个运行命令、一个小练习和完成检查。

## 代码地图

| 文件 | 作用 |
|---|---|
| `config.py` | 读取和验证模型配置 |
| `llm.py` | 连接模型并规范化响应 |
| `tools.py` | 工具注册、执行和沙箱边界 |
| `loop.py` | 智能体循环、上下文和错误恢复 |
| `cli.py` | 命令行交互 |
| `tests/test_loop.py` | 用假模型验证完整决策循环 |

## 安全边界

第一版只能读取 `sandbox/` 中的 UTF-8 文本文件，不提供写入、删除或 Shell 命令执行能力。

- 计算器使用 `ast` 解析，不调用 `eval()`。
- 文件路径解析后必须仍位于 `sandbox/` 内。
- 单次文件读取最多 20 KB。
- 工具输出进入上下文前最多保留 8000 个字符。
- 单次任务最多执行配置的模型轮次。
- 失败任务会回滚部分消息，避免污染下一轮上下文。

## 下一步练习

完成第七课后，可以继续增加：

- `word_count`：统计文本词数。
- 本地笔记搜索：先设计索引，再给模型提供搜索结果。
- 网页研究：必须补充超时、来源引用、内容截断和网络失败恢复。
- 长期记忆：单独设计存储、检索、删除和隐私边界。

不要直接从“能调用命令”开始扩展。先明确工具能做什么、不能做什么、失败时返回什么。
