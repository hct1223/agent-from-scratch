# 第 1 课：第一次模型调用

## 学习目标

完成本课后，你应该能够：

1. 说明 `system`、`user` 和 `assistant` 三种消息的作用。
2. 找到程序读取 API 地址、密钥、模型名和超时的位置。
3. 解释一次普通问答为什么只需要一轮模型调用。

## 核心概念

智能体首先是一个会维护消息列表的模型客户端。第一轮请求至少包含：

```text
system    定义身份和行为边界
user      用户这次提出的问题
```

模型返回一条 `assistant` 消息。如果消息里没有工具调用，这条消息的文本就是最终答案。

```text
用户 ──► system + user ──► 模型 ──► assistant 文本 ──► 用户
```

## 对应代码

- `src/agent_lab/config.py`：读取并验证 `AGENT_*` 环境变量。
- `src/agent_lab/llm.py`：调用 OpenAI 兼容的 Chat Completions 接口。
- `src/agent_lab/cli.py`：接收输入并显示最终回答。

关键函数是 `OpenAIChatClient.complete()`：

```python
response = self._client.chat.completions.create(
    model=self._model,
    messages=list(messages),
    tools=list(tools),
    tool_choice="auto",
)
```

暂时可以把 `tools` 理解为“随请求一起告诉模型有哪些能力可用”。后续课程才会真正执行工具。

## 运行方式

先完成 README 中的安装和 `.env` 配置，然后运行：

```bash
agent-lab
```

输入：

```text
你好，请用一句话介绍你自己。
```

预期看到类似流程：

```text
[状态] 正在思考
智能体> 我是一个可以调用工具完成基础任务的智能体。
```

## 代码导读

1. `load_settings()` 从环境读取配置，缺少密钥或模型名时直接报错。
2. `Settings` 中的 `api_key` 使用 `repr=False`，避免调试输出时泄露密钥。
3. `OpenAIChatClient` 创建客户端，但此时还没有发起网络请求。
4. `complete()` 才真正发送消息。
5. `cli.py` 把 `result.final_text` 输出给用户。

如果模型直接返回文本，`AgentRunner` 会结束任务，不进入工具调用。

## 小练习

在 `.env` 中设置：

```dotenv
AGENT_MAX_ROUNDS=1
```

重新问一个不需要工具的问题。解释为什么轮次上限是 1，任务仍然可以成功。

提示：这里的“轮次”表示最多请求模型几次，不表示必须请求几次。

## 完成检查

- 你能指出密钥在哪里读取，以及为什么 `repr(settings)` 不包含密钥。
- 你能画出 `system + user → assistant` 的最小消息流。
- 你能解释“直接回答”和“工具调用”在响应上的区别。
- 你知道 `AGENT_MAX_ROUNDS` 控制的是模型轮次，而不是工具数量。
