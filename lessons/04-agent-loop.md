# 第 4 课：实现智能体循环

## 学习目标

完成本课后，你应该能够：

1. 解释完整的“模型 → 工具 → 模型”循环。
2. 理解轮次计数、连续工具调用和终止条件。
3. 说明失败任务为什么需要回滚上下文。

## 核心概念

工具调用通常不会在一次模型请求中完成。程序必须先执行工具，再把结果交回模型：

```text
消息历史
   │
   ▼
请求模型 ◄──────────────┐
   │                     │
   ├── 普通文本 ──► 返回答案并结束
   │                     │
   └── tool_calls         │
          │              │
          ▼              │
      执行工具            │
          │              │
          ▼              │
     追加 tool 消息 ─────┘
```

如果没有最终答案，循环最多执行 `AGENT_MAX_ROUNDS` 次模型请求。达到上限后，程序明确报错，不伪造成功回答。

## 对应代码

打开 `src/agent_lab/loop.py`，重点阅读 `AgentRunner.run()`。

核心结构是：

```python
for round_number in range(1, self._max_rounds + 1):
    response = self._model.complete(self.messages, self._tools.specs())
    self.messages.append(response.assistant_message)

    if not response.tool_calls:
        return AgentResult(
            final_text=response.content.strip(),
            rounds=round_number,
            tool_calls=tool_call_count,
        )

    for call in response.tool_calls:
        output = self._tools.execute(call.name, call.arguments)
        self.messages.append(
            {
                "role": "tool",
                "tool_call_id": call.id,
                "content": output,
            }
        )
```

实际代码比这段更完整：它会包装模型错误、截断工具结果、记录事件，并在失败时恢复之前的消息快照。

## 运行方式

运行连续工具测试：

```bash
pytest tests/test_loop.py::test_multiple_tool_calls_are_returned_in_order -v
```

预期：1 项测试通过。

该测试中的假模型一次请求两个工具：

```text
call-1  calculator
call-2  current_time
```

程序按顺序执行，并分别追加对应 `tool_call_id` 的结果，然后再次请求模型生成最终文本。

## 代码导读

`rounds` 和 `tool_calls` 是两个不同计数：

- `rounds`：模型被调用了几次。
- `tool_calls`：工具实际被执行了几次。

一个 assistant 响应可以请求多个工具，所以工具数可能大于轮次。

如果模型持续请求工具，循环会在达到上限后抛出 `AgentError`。`AgentRunner` 保存任务开始前的 `snapshot`，异常发生后把消息列表恢复到快照，避免下一轮对话携带一个未完成任务的半截消息。

## 小练习

为以下场景画出消息顺序：

1. 用户要求计算并查询时间。
2. 模型一次返回两个工具请求。
3. 程序执行两个工具。
4. 模型看到两个结果后返回最终答案。

标明每一步的 `role`、`tool_call_id` 以及是否需要再次调用模型。

## 完成检查

- 你知道循环何时继续、何时返回答案。
- 你能区分模型轮次和工具执行次数。
- 你能解释轮次上限为什么是费用和失控保护。
- 你知道失败任务回滚不会删除之前成功对话。
