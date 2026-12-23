# 第 2 课：定义工具

## 学习目标

完成本课后，你应该能够：

1. 说出一个工具定义的三部分。
2. 区分“模型可见的工具说明”和“真正执行的 Python 函数”。
3. 理解 JSON Schema 如何约束工具参数。

## 核心概念

模型不能直接运行 Python 代码。它只能返回一个结构化请求，例如：

```json
{
  "name": "calculator",
  "arguments": "{\"expression\":\"2*(3+4)\"}"
}
```

程序收到请求后，根据工具名找到真正的 Python 函数并执行。

本项目用 `ToolDefinition` 保存三部分：

```python
@dataclass(frozen=True)
class ToolDefinition:
    name: str
    spec: dict[str, Any]
    handler: ToolHandler
```

- `name`：程序内部查找工具的名字。
- `spec`：发送给模型的描述和 JSON Schema。
- `handler`：收到参数后执行的 Python 函数。

## 对应代码

打开 `src/agent_lab/tools.py`，重点阅读：

- `ToolDefinition`
- `ToolRegistry.specs()`
- `ToolRegistry.execute()`
- `build_default_registry()`

计算器在模型侧的说明类似：

```json
{
  "name": "calculator",
  "description": "计算只包含数字、括号和基础算术运算符的表达式。",
  "parameters": {
    "type": "object",
    "properties": {
      "expression": {"type": "string"}
    },
    "required": ["expression"]
  }
}
```

模型真正看到的不是 `calculator()` 的源码，而是这段说明。

## 运行方式

运行计算器相关测试：

```bash
pytest tests/test_tools.py -k calculator -v
```

预期：6 项测试通过，包括正常计算、危险表达式、指数限制、语法错误和除零。

你也可以在 Python 中直接查看模型会收到的工具说明：

```bash
python -c "from agent_lab.tools import build_default_registry; import json; print(json.dumps(build_default_registry().specs(), ensure_ascii=False, indent=2))"
```

## 代码导读

`ToolRegistry` 本身不实现业务逻辑，它只负责：

1. 保存工具定义。
2. 把工具说明提供给模型。
3. 根据名字找到处理器。
4. 把参数解析、业务错误和未知工具转换为统一结果。

工具成功时返回：

```json
{"ok": true, "result": {"value": 14}}
```

工具失败时返回：

```json
{"ok": false, "error": {"code": "invalid_expression", "message": "表达式语法错误"}}
```

统一格式让模型、循环和测试都能稳定处理成功与失败。

## 小练习

暂时修改计算器 `description`，增加一句：

```text
适合基础四则运算，不处理单位换算。
```

重新查看注册表输出。然后回答：模型是否能看到 Python 函数的 `if` 分支？为什么？

修改完成后可以恢复原说明，或者保留这段更明确的边界描述。

## 完成检查

- 你能指出 `ToolDefinition` 的 `name`、`spec` 和 `handler`。
- 你知道 JSON Schema 是给模型看的约束，不是权限系统。
- 你能解释为什么工具错误也要转换成结构化 JSON。
- 你知道模型本身不会自动执行 Python 工具。
