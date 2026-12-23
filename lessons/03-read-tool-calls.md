# 第 3 课：读取工具调用

## 学习目标

完成本课后，你应该能够：

1. 识别 assistant 消息中的 `tool_calls`。
2. 解释 `tool_call_id` 如何把请求与结果配对。
3. 追踪一次“模型请求工具 → 程序执行 → 模型回答”的消息顺序。

## 核心概念

当模型决定使用工具时，它返回的不是普通文本，而是一组工具请求：

```json
{
  "role": "assistant",
  "content": null,
  "tool_calls": [
    {
      "id": "call-1",
      "type": "function",
      "function": {
        "name": "calculator",
        "arguments": "{\"expression\":\"2*(3+4)\"}"
      }
    }
  ]
}
```

程序执行后，把结果作为 `tool` 消息追加：

```json
{
  "role": "tool",
  "tool_call_id": "call-1",
  "content": "{\"ok\":true,\"result\":{\"value\":14}}"
}
```

`tool_call_id` 必须与请求中的 `id` 相同。模型一次请求多个工具时，程序会为每个请求分别返回一条 tool 消息。

## 对应代码

重点阅读：

- `src/agent_lab/llm.py` 中的 `ModelToolCall`
- `assistant_message_from_reply()`
- `src/agent_lab/loop.py` 中追加 tool 消息的位置
- `tests/test_loop.py::test_one_tool_call_then_final_answer`

`ModelToolCall` 是项目内部的数据结构：

```python
@dataclass(frozen=True)
class ModelToolCall:
    id: str
    name: str
    arguments: str
```

它把第三方 SDK 的不同响应形式转换成项目自己能稳定处理的对象。

## 运行方式

运行单工具测试：

```bash
pytest tests/test_loop.py::test_one_tool_call_then_final_answer -v
```

预期：1 项测试通过。

这个测试使用假模型，不会访问网络。它先返回计算器请求，再返回“答案是 14”。

## 代码导读

一次成功请求依次产生五条消息：

1. `system`：固定行为边界。
2. `user`：请计算 `2*(3+4)`。
3. `assistant`：包含 `call-1` 的计算器请求。
4. `tool`：`call-1` 的计算成功结果。
5. `assistant`：根据结果生成的最终文本。

第二次调用模型时，模型能看到前面的工具请求和工具结果，因此可以基于真实结果回答。

## 小练习

在 `tests/test_loop.py` 中找到：

```python
tool_messages = [m for m in runner.messages if m["role"] == "tool"]
```

在纸或笔记中写出 `runner.messages` 五条消息的 `role` 顺序，并标出：

- 哪条消息包含工具名。
- 哪条消息包含工具结果。
- 哪两个位置使用了相同的 `call-1`。

## 完成检查

- 你能解释 `content: null` 为什么可以同时出现工具请求。
- 你知道 `tool_call_id` 不是随意生成的展示编号，而是配对依据。
- 你能区分 assistant 的“请求执行”和程序的“实际执行”。
- 你能说明工具结果为什么必须回到模型。
