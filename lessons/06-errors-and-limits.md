# 第 6 课：错误与边界

## 学习目标

完成本课后，你应该能够：

1. 区分配置错误、模型请求错误和工具错误。
2. 解释结构化工具错误如何帮助模型修正参数。
3. 说明路径越界、文件大小、输出截断和轮次上限的保护作用。

## 核心概念

错误不等于程序立刻崩溃。不同层级的错误有不同处理策略：

| 层级 | 示例 | 处理 |
|---|---|---|
| 配置 | 缺少密钥 | 启动时提示并退出 |
| 模型请求 | 网络失败、地址错误 | 当前任务失败，CLI 可继续 |
| 工具 | JSON 错误、非法表达式 | 作为 tool 消息返回模型 |

工具错误使用稳定结构：

```json
{
  "ok": false,
  "error": {
    "code": "invalid_expression",
    "message": "表达式语法错误"
  }
}
```

`code` 方便测试和程序判断，`message` 帮助模型理解如何修正。

## 对应代码

打开 `src/agent_lab/tools.py`：

- `ToolRegistry.execute()`
- `calculator()`
- `sandboxed_reader()`

打开 `src/agent_lab/loop.py`：

- `truncate_tool_output()`
- `AgentRunner.run()`

关键保护：

1. 计算器只接受 `ast` 解析后的数字与基础算术节点。
2. 文件读取先 `resolve()`，再用 `relative_to(root)` 检查是否仍在 sandbox。
3. 文件超过 20 KB 时拒绝读取。
4. 工具输出最多保留 8000 个字符。
5. 单次任务最多执行配置的模型轮次。
6. 失败任务回滚部分消息。

## 运行方式

运行工具和循环边界测试：

```bash
pytest tests/test_tools.py tests/test_loop.py -v
```

预期：21 项测试通过。

启动 CLI 后可以尝试：

```text
请计算 __import__('os')
```

模型可能调用计算器。工具不会执行 Python，而是返回 `invalid_expression`，随后模型应说明无法计算。

还可以尝试：

```text
请读取 ../README.md
```

文件读取工具应拒绝 sandbox 之外的路径。

## 代码导读

计算器使用：

```python
tree = ast.parse(expression, mode="eval")
value = _evaluate_expression(tree)
```

它从未调用 `eval()`。未知节点类型、函数调用、变量名和属性访问都会落到拒绝分支。

文件读取的关键不是检查字符串是否包含 `..`，而是解析真实路径后检查它是否仍在根目录内：

```python
candidate = (root / relative_path).resolve()
safe_relative = candidate.relative_to(root)
```

输出截断保护上下文不被单个工具结果占满：

```python
output = truncate_tool_output(
    self._tools.execute(call.name, call.arguments)
)
```

## 小练习

分别触发以下错误并记录返回的 `code`：

1. 计算器表达式 `2 +`。
2. 计算器表达式 `2**100`。
3. 读取 `../README.md`。
4. 读取超过 20 KB 的文件。

然后观察模型是否会修正参数、换方法或明确告知失败。

## 完成检查

- 你能解释为什么工具错误应回到模型。
- 你知道 `eval()` 与 `ast` 安全求值的区别。
- 你知道路径字符串检查不足以阻止符号链接越界。
- 你能说明轮次上限和输出截断分别防什么问题。
- 你知道模型请求失败不会打印 API 密钥。
